"""Compare complete tariff families on validation and archived development splits."""
import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean

import torch

from environment.scenarios import ROOT, default_plant
from environment.scenarios_v2 import read_split_v2
from environment.tariff import load_tariff
from controllers.tariff import ThermalMPC
from scripts.accuracy import parameter_cases
from scripts.evaluate_tariff import baselines, tune_feedforward
from scripts.evaluation import write_csv
from scripts.evidence_v3 import holm
from scripts.mpc_comparison_v3 import controller as calibrated_mpc
from scripts.paired_statistics import paired_summary
from scripts.train import save_json
from scripts.train_tariff_v3 import MODELS, RESULTS, TariffPolicyV3, configuration, tariff_episode


def selected(validation, budget, variants, seeds):
    rows, policies = [], {}
    for variant, seed in product(variants, seeds):
        record_path = RESULTS / f"candidate_{budget}" / variant / f"seed_{seed}" / "progress.json"
        if not record_path.exists():
            raise ValueError(f"Missing full validation record: {variant} seed {seed}")
        completed = json.loads(record_path.read_text())
        if completed["steps"] != budget:
            raise ValueError(f"Training still in progress: {variant} seed {seed}")
        step = int(completed["best"].removeprefix("steps_"))
        records = [json.loads(line) for line in record_path.with_name("validation.jsonl").read_text().splitlines()]
        row = next(r for r in reversed(records) if r["steps"] == step)
        fields = ("variant", "seed", "steps", "profile", "oracle_only", "cost",
                  "minutes_outside", "successful", "catastrophic", "validation_scenarios")
        rows.append({f: row[f] for f in fields} | {"budget": budget, "seconds": completed["seconds"]})
        if validation:
            checkpoint = MODELS / f"candidate_{budget}" / variant / f"seed_{seed}" / completed["best"]
            policies[(variant, seed)] = TariffPolicyV3.load(checkpoint)
    return rows, policies


def rank(rows):
    rows_by_variant = defaultdict(list)
    for row in rows:
        if not row["oracle_only"]:
            rows_by_variant[row["variant"]].append(row)
    if not rows_by_variant:
        raise ValueError("At least one deployable variant is needed.")
    return min(rows_by_variant, key=lambda name: tuple(mean(row[field] for row in rows_by_variant[name]) * multiplier
               for field, multiplier in (("catastrophic", 1), ("successful", -1),
                                          ("minutes_outside", 1), ("cost", 1))))


def success_rules(row):
    thermal = row["completed"] and row["minutes_outside"] <= 14.4
    return {"tariff_rule_success": thermal, "study_rule_success": thermal and row["mae"] <= .8}


def evaluate(policies, groups, validation, *, gain=None, margins=None):
    tariff = load_tariff()
    params = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    if gain is None:
        gain = tune_feedforward(validation, tariff)
    for split, cases in groups.items():
        for supervised, case in product((False, True), cases):
            traditional = baselines(case, params, tariff, gain)
            if margins is None:
                traditional["MPC (nominal plant)"] = ThermalMPC(default_plant(), tariff)
            else:
                traditional.pop("MPC (known plant)")
            candidates = {(name, None): (controller, {"environment": {}, "oracle_only": name == "MPC (known plant)"})
                          for name, controller in traditional.items()} | policies
            if margins is not None:
                for name, margin in margins.items():
                    policy, options = calibrated_mpc(name, case, tariff, margin)
                    candidates[name, None] = (policy, {"environment": options, "oracle_only": name == "oracle_mpc"})
            for (controller, seed), (policy, settings) in candidates.items():
                trace, metric = tariff_episode(policy, case, settings["environment"], supervise=supervised)
                yield {"split": split, "scenario": case.identifier, "stress_type": case.kind,
                       "supervised": supervised, "controller": controller, "seed": seed,
                       "oracle_only": settings["oracle_only"], "termination": trace[-1]["end_reason"],
                       **metric, **success_rules(metric)}


def _evaluate_archived_batch(payload):
    checkpoints, split, cases, gain, margins = payload
    torch.set_num_threads(1)
    policies = {key: TariffPolicyV3.load(path) for key, path in checkpoints.items()}
    return list(evaluate(policies, {split: cases}, (), gain=gain, margins=margins))


def evaluate_archived_family(validation_rows, budget, split, cases, validation, jobs=3):
    if split not in ("test", "robustness"):
        raise ValueError("Family replay is limited to archived development scenarios.")
    if not cases or jobs < 1:
        raise ValueError("Provide archive scenarios and at least one replay worker.")
    checkpoints = {}
    for row in validation_rows:
        name, seed, step = row["variant"], row["seed"], row["steps"]
        checkpoints[name, seed] = MODELS / f"candidate_{budget}" / name / f"seed_{seed}" / f"steps_{step:07d}"
    gain = tune_feedforward(validation, load_tariff())
    with (ROOT / "results/v3/mpc_frozen_summary.csv").open(encoding="utf-8", newline="") as handle:
        margins = {row["controller"]: float(row["selected_margin_c"]) for row in csv.DictReader(handle)
                   if row["split"] == split}
    if set(margins) != {"nominal_mpc", "adaptive_mpc", "oracle_mpc"}:
        raise ValueError("The archived family requires all three validation-calibrated MPC margins.")
    count = min(len(cases), jobs)
    if count == 1:
        return _evaluate_archived_batch((checkpoints, split, cases, gain, margins))
    batches = [cases[index::count] for index in range(count)]
    work = [(checkpoints, split, batch, gain, margins) for batch in batches]
    print(f"Replaying {split} on {count} independent CPU workers.", flush=True)
    with ProcessPoolExecutor(max_workers=count) as pool:
        rows = [row for completed in pool.map(_evaluate_archived_batch, work) for row in completed]
    order = {case.identifier: i for i, case in enumerate(cases)}
    return sorted(rows, key=lambda row: (row["supervised"], order[row["scenario"]]))


def per_seed(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in ("split", "supervised", "controller", "seed"))
        groups[key].append(row)
    for (split, safety, controller, seed), episodes in groups.items():
        yield {"split": split, "supervised": safety, "controller": controller, "seed": seed,
               "scenarios": len(episodes), "cost": mean(row["cost"] for row in episodes),
               "minutes_outside": mean(row["minutes_outside"] for row in episodes),
               "study_rule_successes": sum(row["study_rule_success"] for row in episodes),
               "tariff_rule_successes": sum(row["tariff_rule_success"] for row in episodes),
               "catastrophic": sum(row["catastrophic"] for row in episodes)}


def comparisons(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row["supervised"]].append(row)
    for (split, safety), group in groups.items():
        names = sorted({row["controller"] for row in group if row["seed"] is not None})
        baselines_present = sorted({row["controller"] for row in group if row["seed"] is None})
        family = []
        for baseline, name, metric in product(baselines_present, names, ("cost", "minutes_outside", "kwh")):
            ref = {row["scenario"]: row for row in group if row["controller"] == baseline}
            peers = [row for row in group if row["controller"] == name]
            pairs = [(r["scenario"], r["seed"], ref[r["scenario"]], r) for r in peers]
            report = paired_summary(pairs, metric)
            base_mean = mean(r[2][metric] for r in pairs)
            adjusted_percent = 100 * report["difference"] / base_mean if base_mean else None
            seed_values = report["per_seed"].values()
            family.append({"split": split, "supervised": safety, "baseline": baseline,
                           "candidate": name, "metric": metric, "difference_baseline_minus_candidate": report["difference"],
                           "percent_saving": adjusted_percent, "ci95_lower": report["ci95"][0],
                           "ci95_upper": report["ci95"][1], "seed_min": min(seed_values), "seed_max": max(seed_values),
                           "p_raw": report["wilcoxon"]["p"], "effect_dz": report["effect_dz"],
                           "rank_biserial": report["wilcoxon"]["rank_biserial"], "scenarios": report["cases"]})
        for row, p in zip(family, holm([row["p_raw"] for row in family])):
            yield row | {"p_holm": p, "family_size": len(family)}


def main():
    cfg = configuration()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-summary", action="store_true")
    parser.add_argument("--validation-progress", action="store_true",
                        help="Report complete development cohorts without selecting or evaluating a policy.")
    parser.add_argument("--budget", default=cfg["full_steps"], type=int)
    parser.add_argument("--variant", action="append", choices=[key for key in cfg["variants"] if key.startswith("randomized_")])
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    variants = args.variant or [key for key in cfg["variants"] if key.startswith("randomized_")]
    if args.smoke_summary:
        records = []
        for path in sorted((RESULTS / "smoke").glob("*/seed_*/progress.json")):
            record = json.loads(path.read_text())
            if record["variant"] in variants:
                fields = ("variant", "seed", "steps", "latest", "cost", "minutes_outside", "successful",
                          "seconds", "checkpoint_reloaded")
                records.append({field: record[field] for field in fields} | {"evidence": "smoke"})
        if not records:
            raise ValueError("No smoke records found.")
        write_csv(ROOT / "results/v3/tariff_smoke_attempts.csv", records)
        return
    if args.validation_progress:
        rows = []
        for variant in variants:
            folder = RESULTS / f"candidate_{args.budget}" / variant
            records = [folder / f"seed_{seed}" / "progress.json" for seed in cfg["seeds"]]
            if not all(path.exists() and json.loads(path.read_text())["steps"] == args.budget for path in records):
                continue
            completed, _ = selected(False, args.budget, [variant], cfg["seeds"])
            rows.extend(completed)
        if not rows:
            parser.error("No variant has all configured seeds complete at the requested budget.")
        write_csv(ROOT / "results/v3/crossplant_completed_validation.csv", rows)
        by_variant = defaultdict(list)
        for row in rows:
            by_variant[row["variant"]].append(row)
        pooled = []
        for name, outcomes in by_variant.items():
            result = {"variant": name, "seeds": len(outcomes), "budget": args.budget, "evidence": "development validation"}
            for metric in ("cost", "minutes_outside", "successful"):
                values = [row[metric] for row in outcomes]
                for statistic, function in (("mean", mean), ("min", min), ("max", max)):
                    result[f"{metric}_{statistic}"] = function(values)
            pooled.append(result)
        write_csv(ROOT / "results/v3/crossplant_completed_validation_spread.csv", pooled)
        print(f"Recorded {len(rows)} completed validation runs across {len(pooled)} variants.")
        return
    rows, policies = selected(args.evaluate or args.sensitivity, args.budget, variants, cfg["seeds"])
    out = ROOT / "results/v3"
    winner = rank(rows)
    record = {"selection_scope": "validation_v2", "variant": winner, "variants": variants,
              "seeds": cfg["seeds"], "candidate_steps": args.budget}
    lock = out / "randomized_selection.json"
    if lock.exists() and json.loads(lock.read_text()) != record:
        raise ValueError("Validation selection is already locked to another protocol.")
    save_json(lock, record)
    write_csv(out / "randomized_validation_per_seed.csv", rows)
    print(f"Validation selected {winner}.")
    if args.evaluate or args.sensitivity:
        torch.set_num_threads(1)
        groups = {}
        if args.evaluate:
            groups.update({name: read_split_v2(name) for name in ("test_v2", "test_ood")})
        if args.sensitivity:
            groups["legacy_sensitivity"] = parameter_cases(64)[0]
        # The oracle is kept alongside the selected deployable policy for diagnostic comparison.
        subset = {key: val for key, val in policies.items() if key[0] in (winner, "randomized_oracle", "randomized_reference")}
        result = list(evaluate(subset, groups, read_split_v2("validation_v2")))
        prefix = "randomized_archived" if args.evaluate else "randomized_sensitivity"
        write_csv(out / f"{prefix}_episodes.csv", result)
        write_csv(out / f"{prefix}_per_seed.csv", list(per_seed(result)))
        write_csv(out / f"{prefix}_paired.csv", list(comparisons(result)))


if __name__ == "__main__":
    main()
