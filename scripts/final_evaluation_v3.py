"""Lock v3 selections and evaluate the untouched holdouts at most once per operating point."""
import argparse
import csv
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import sqlite3
from statistics import mean

import torch

from controllers import PID, Thermostat
from controllers.mpc_v3 import AdaptiveMPC
from controllers.ppo_controller import PPOController
from controllers.tariff import FeedForwardPID, TariffFeedback, ThermalMPC
from environment.plant import Plant
from environment.scenarios import ROOT, Scenario, default_plant
from environment.tariff import load_tariff
from environment.temperature_env import FIXED_GOAL
from scripts.evidence_v3 import holm
from scripts.evaluation import simulate
from scripts.final_splits_v3 import final_path, verify
from scripts.paired_statistics import paired_summary
from scripts.tariff_family_v3 import FAMILIES
from scripts.tariff_report_v3 import rank, success_rules
from scripts.train_tariff import TariffPolicy, run_path
from scripts.train_tariff_v3 import TariffPolicyV3, tariff_episode


OUT = ROOT / "results/v3/final"
GOAL_SPLITS = ("test_final_v3", "robustness_final_v3")
TARIFF_SPLITS = (*GOAL_SPLITS, "randomized_final_v3", "ood_final_v3")
BUDGET = 500_000
SEEDS = (11, 29, 47, 71, 101)
SOURCE = ROOT / "results/v3"
INCUMBENT = "Archived tariff PPO"
RELEASE_FILES = ("evaluation_lock.json", "goal_episodes.csv", "tariff_episodes.csv", "per_seed.csv",
                 "paired_comparisons.csv", "target_status.json")


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    if path.suffix == ".json":
        # Git checks out JSON as LF. Windows-generated records can contain CRLF.
        return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verify_published():
    expected = json_file(OUT / "release_hashes.json")
    actual = {name: sha(OUT / name) for name in RELEASE_FILES}
    if actual != expected:
        raise ValueError("A published final measurement or report differs from its release digest.")
    lock = json_file(OUT / "evaluation_lock.json")
    if lock["scenarios"] != verify():
        raise ValueError("The frozen scenario manifest differs from the final evaluation lock.")
    for group in lock["groups"].values():
        for row in [*group["policies"], *group.get("reference_policies", ())]:
            checkpoint = ROOT / row["checkpoint"]
            if any(sha(checkpoint / name) != value for name, value in row["files_sha256"].items()):
                raise ValueError(f"Published checkpoint changed: {row['checkpoint']}")
    print("Verified the published final measurements, frozen inputs and locked policies.")


def full_selection(file):
    if not file.exists():
        raise ValueError(f"Missing validation selection: {file.relative_to(ROOT)}")
    row = json_file(file)
    budget_field = "candidate_budget" if file.name == "goal_selection.json" else "candidate_steps"
    if row.get(budget_field) != BUDGET or tuple(row.get("seeds", ())) != SEEDS:
        raise ValueError(f"Expected complete five-seed full budget selection: {file.name}")
    return row["variant"]


def checkpoint_family(task, variant, category):
    folder = ROOT / "models/v3" / task / category / variant
    result = []
    for seed in SEEDS:
        run = folder / f"seed_{seed}"
        progress = json_file(run / "progress.json")
        if progress["steps"] != BUDGET or progress["variant"] != variant or progress["seed"] != seed:
            raise ValueError(f"Training is incomplete or incompatible for {variant} seed {seed}.")
        checkpoint = run / progress["best"]
        names = ["policy.zip", "checkpoint.json"]
        if task == "goal":
            names.append("normalization.npz")
        result.append({"task": task, "variant": variant, "seed": seed,
                       "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
                       "files_sha256": {name: sha(checkpoint / name) for name in names}})
    return result


def incumbent_checkpoints():
    records = []
    for seed in SEEDS:
        folder = run_path("ppo", seed, False, 24, "frozen")
        progress = json_file(folder / "progress.json")
        if not progress["complete"] or progress["steps"] != BUDGET or progress["seed"] != seed:
            raise ValueError(f"Incomplete archived tariff PPO checkpoint for seed {seed}.")
        best = folder / progress["best"]
        records.append({"task": "tariff", "variant": INCUMBENT, "seed": seed,
                        "checkpoint": best.relative_to(ROOT).as_posix(),
                        "files_sha256": {name: sha(best / name) for name in ("checkpoint.json", "policy.zip")}})
    return records


def primary_nominal(variants):
    candidates = {}
    for family in ("control", "algorithms"):
        path = SOURCE / f"{family}_500000_validation_per_seed.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                name, seed = row["variant"], int(row["seed"])
                if name in variants:
                    candidates[name, seed] = {"variant": name, "oracle_only": False,
                                              **{key: float(row[key]) for key in
                                                 ("catastrophic", "successful", "minutes_outside", "cost")}}
    if set(candidates) != {(variant, seed) for variant in variants for seed in SEEDS}:
        raise ValueError("Every shortlisted nominal candidate needs a complete validation record.")
    return rank(list(candidates.values()))


def algorithm_evidence():
    """Require completed training and paired archive outcomes for every algorithm and seed."""
    names = FAMILIES["algorithms"]
    expected = {(name, seed) for name in names for seed in SEEDS}
    prefix = f"algorithms_{BUDGET}"
    with (SOURCE / f"{prefix}_validation_per_seed.csv").open(encoding="utf-8", newline="") as handle:
        validation = list(csv.DictReader(handle))
    completed = {(r["variant"], int(r["seed"])) for r in validation
                 if int(r["budget"]) == BUDGET and int(r["validation_scenarios"]) > 0 and float(r["seconds"]) > 0}
    if completed != expected or len(validation) != len(expected):
        raise ValueError("Matched full-budget validation records are missing or duplicated.")
    with (SOURCE / f"{prefix}_archived_per_seed.csv").open(encoding="utf-8", newline="") as handle:
        archive = [r for r in csv.DictReader(handle) if r["seed"]]
    cases = {int(row["scenarios"]) for row in archive}
    evaluated = {(row["controller"], int(row["seed"]), row["supervised"]) for row in archive}
    if (len(archive) != 2 * len(expected) or len(cases) != 1 or min(cases) <= 0
            or evaluated != {(name, seed, mode) for name, seed in expected for mode in ("True", "False")}):
        raise ValueError("Algorithm replay requires identical scenario counts and both supervision modes.")
    return {"variants": list(names), "training_runs": len(completed), "transitions_per_run": BUDGET,
            "test_scenarios_per_run": min(cases), "validation_sha256": sha(SOURCE / f"{prefix}_validation_per_seed.csv"),
            "archive_sha256": sha(SOURCE / f"{prefix}_archived_per_seed.csv")}


def preparation():
    goal = full_selection(SOURCE / "goal_selection.json")
    randomized = full_selection(SOURCE / "randomized_selection.json")
    algorithm = full_selection(SOURCE / "algorithms_500000_selection.json")
    control = full_selection(SOURCE / "control_500000_selection.json")
    stress = full_selection(SOURCE / "stress_500000_selection.json")
    nominal_variants = tuple(sorted({algorithm, control}))
    primary = primary_nominal(nominal_variants)
    groups = {}
    for label, split, variants in (
        ("goal", GOAL_SPLITS, (goal,)),
        ("nominal", ("test_final_v3",), nominal_variants),
        ("stress", ("robustness_final_v3",), (stress,)),
        ("randomized", ("randomized_final_v3", "ood_final_v3"), (randomized,)),
    ):
        task = "goal" if label == "goal" else "tariff"
        category = f"confirm_{BUDGET}" if task == "goal" else f"candidate_{BUDGET}"
        groups[label] = {"task": task, "splits": split,
                         "policies": [entry for variant in variants for entry in checkpoint_family(task, variant, category)]}
    groups["nominal"]["reference_policies"] = incumbent_checkpoints()
    params_path = ROOT / "results/metrics/baseline_parameters.json"
    baseline_calibration = {}
    for profile in ("frozen", "randomized"):
        summaries = SOURCE / f"mpc_{profile}_summary.csv"
        with summaries.open(newline="", encoding="utf-8") as handle:
            margins = {row["controller"]: float(row["selected_margin_c"]) for row in csv.DictReader(handle)}
        source = ROOT / "results/v2" / f"tariff_{profile}_24_ppo/paired_summary.json"
        baseline_calibration[profile] = {"margins": margins,
                                         "feedforward_gain": json_file(source)["feedforward_gain"]}
    return {"scenarios": verify(), "groups": groups, "nominal_primary_selection": primary,
            "algorithm_comparison": algorithm_evidence(),
            "baseline_parameters_sha256": sha(params_path),
            "baseline_parameters": json_file(params_path), "baseline_calibration": baseline_calibration,
            "nominal_plant": asdict(default_plant()), "tariff": asdict(load_tariff()),
            "supervised": False, "goal_metric": "terminated in the goal after the required hold",
            "study_rule": "full horizon, MAE at most 0.8 C, at most 14.4 minutes outside",
            "tariff_rule": "full horizon, at most 14.4 minutes outside"}


class EpisodeLedger:
    def __init__(self, path):
        self.connection = sqlite3.connect(path)
        with self.connection:
            self.connection.execute("CREATE TABLE IF NOT EXISTS runs (identifier TEXT PRIMARY KEY, "
                                    "status TEXT NOT NULL, details TEXT)")

    def run(self, identifier, action):
        row = self.connection.execute("SELECT status, details FROM runs WHERE identifier = ?", (identifier,)).fetchone()
        if row:
            if row[0] == "done":
                return json.loads(row[1])
            raise ValueError(f"Held-out episode was already attempted and has no completed result: {identifier}")
        with self.connection:
            self.connection.execute("INSERT INTO runs VALUES (?, 'running', NULL)", (identifier,))
        try:
            details = action()
        except BaseException as error:
            with self.connection:
                self.connection.execute("UPDATE runs SET status='failed', details=? WHERE identifier=?",
                                        (str(error), identifier))
            raise
        clean = {key: value if value == value else None for key, value in details.items()}
        with self.connection:
            self.connection.execute("UPDATE runs SET status='done', details=? WHERE identifier=?",
                                    (json.dumps(clean, allow_nan=False), identifier))
        return clean


def final_cases(split):
    return [Scenario(**(row | {"plant": Plant(**row["plant"])})) for row in json_file(final_path(split))]


def conventional(task, split, case, lock, tariff):
    params = lock["baseline_parameters"]
    pid = PID(**params["PID"])
    thermostat = Thermostat(**params["Thermostat"])
    if task == "goal":
        return [("PID", None, pid, {}), ("Thermostat", None, thermostat, {})]
    profile = "frozen" if split in GOAL_SPLITS else "randomized"
    calibration = lock["baseline_calibration"][profile]
    margins = calibration["margins"]
    nominal = Plant(**lock["nominal_plant"])
    return [
        ("PID", None, TariffFeedback(pid, nominal.target), {}),
        ("Thermostat", None, TariffFeedback(thermostat, nominal.target), {}),
        ("Feed-forward PID", None, FeedForwardPID(nominal, tariff, calibration["feedforward_gain"]), {}),
        ("Nominal MPC", None, ThermalMPC(nominal, tariff, margin=margins["nominal_mpc"]), {}),
        ("Adaptive MPC", None, AdaptiveMPC(tariff, margin=margins["adaptive_mpc"]), {"identify": True}),
        ("Oracle MPC", None, ThermalMPC(case.plant, tariff, margin=margins["oracle_mpc"]), {}),
    ]


def metrics(task, policy, case, environment, tariff):
    if task == "goal":
        rows, values = simulate(policy, case, False, None, goal=FIXED_GOAL, task="goal")
    else:
        rows, values = tariff_episode(policy, case, environment, tariff=tariff)
        values.update(success_rules(values))
    return {"termination": rows[-1]["end_reason"], **values}


def evaluate(lock, ledger):
    tariff = load_tariff()
    output = {"goal": [], "tariff": []}
    for group in lock["groups"].values():
        task = group["task"]
        policies = []
        for row in [*group["policies"], *group.get("reference_policies", ())]:
            checkpoint = ROOT / row["checkpoint"]
            if {name: sha(checkpoint / name) for name in row["files_sha256"]} != row["files_sha256"]:
                raise ValueError(f"Final policy changed after locking: {row['checkpoint']}")
            if task == "goal":
                policy, environment = PPOController.load(checkpoint), {}
            elif row["variant"] == INCUMBENT:
                policy, environment = TariffPolicy.load(checkpoint), {}
            else:
                policy, info = TariffPolicyV3.load(checkpoint)
                if info["oracle_only"]:
                    raise ValueError("An oracle observation policy cannot be a selected deployable controller.")
                environment = info["environment"]
            policies.append((row["variant"], row["seed"], policy, environment))
        try:
            for split in group["splits"]:
                for case in final_cases(split):
                    episode_policies = [*conventional(task, split, case, lock, tariff), *policies]
                    for name, seed, policy, environment in episode_policies:
                        label = f"{task}/{split}/{case.identifier}/{name}/{seed}"
                        measured = ledger.run(label, lambda: metrics(task, policy, case, environment, tariff))
                        tags = {"task": task, "split": split, "scenario": case.identifier,
                                "stress_type": case.kind, "controller": name, "seed": seed}
                        output[task].append(tags | measured)
        finally:
            if task == "goal":
                for _, _, policy, _ in policies:
                    policy.normalization.close()
    return output


def write_rows(path, rows):
    columns = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def per_seed(episodes):
    groups = {}
    for row in episodes:
        key = tuple(row[name] for name in ("task", "split", "controller", "seed"))
        groups.setdefault(key, []).append(row)
    for (task, split, controller, seed), rows in groups.items():
        fields = ("successful", "catastrophic", "minutes_outside", "kwh")
        if task == "tariff":
            fields += ("cost", "study_rule_success", "tariff_rule_success")
        yield {"task": task, "split": split, "controller": controller, "seed": seed, "scenarios": len(rows),
               **{f: mean(r[f] for r in rows) for f in fields}}


def final_comparisons(episodes):
    comparisons = []
    suites = {(row["task"], row["split"]) for row in episodes}
    for task, split in sorted(suites):
        group = [row for row in episodes if row["task"] == task and row["split"] == split]
        for candidate in sorted({r["controller"] for r in group if r["seed"] is not None}):
            learned = [r for r in group if r["controller"] == candidate]
            references = ["PID", "Nominal MPC", "Oracle MPC"] if task == "tariff" else ["PID"]
            if task == "tariff" and split == GOAL_SPLITS[0] and candidate != INCUMBENT:
                references.append(INCUMBENT)
            for baseline in references:
                indexed = {(r["scenario"], r["seed"]): r for r in group if r["controller"] == baseline}
                pairs = [(r["scenario"], r["seed"],
                          indexed[r["scenario"], r["seed"] if baseline == INCUMBENT else None], r) for r in learned]
                fields = ("successful", "minutes_outside", "kwh", "cost") if task == "tariff" else (
                    "successful", "catastrophic", "minutes_outside", "kwh")
                for field in fields:
                    result = paired_summary(pairs, field)
                    ref = mean(r[2][field] for r in pairs)
                    delta = -result["difference"]
                    seeds = [-value for value in result["per_seed"].values()]
                    comparisons.append({"task": task, "split": split, "candidate": candidate,
                                        "baseline": baseline, "metric": field, "ppo_minus_baseline": delta,
                                        "percent_change": 100 * delta / ref if ref else None,
                                        "ci95_lower": -result["ci95"][1], "ci95_upper": -result["ci95"][0],
                                        "seed_min_difference": min(seeds), "seed_max_difference": max(seeds),
                                        "scenarios": result["cases"], "pairs": result["pairs"],
                                        "rank_biserial": -result["wilcoxon"]["rank_biserial"],
                                        "p_raw": result["wilcoxon"]["p"]})
    return [row | {"p_holm": adjusted} for row, adjusted in
            zip(comparisons, holm([r["p_raw"] for r in comparisons]))]


def target_outcomes(results, lock):
    goal = results["goal"]
    tariff = results["tariff"]
    learned_goal = lock["groups"]["goal"]["policies"][0]["variant"]
    nominal = {p["variant"] for p in lock["groups"]["nominal"]["policies"]}
    cross = lock["groups"]["randomized"]["policies"][0]["variant"]
    stress = lock["groups"]["stress"]["policies"][0]["variant"]

    def group(rows, split, name):
        return [r for r in rows if r["split"] == split and r["controller"] == name]

    def compare(rows, split, name, reference, metric):
        return mean(row[metric] for row in group(rows, split, name)) - mean(
            row[metric] for row in group(rows, split, reference))

    frozen = "test_final_v3"
    robust = "robustness_final_v3"
    confirm_path = SOURCE / "goal_confirmation_validation.csv"
    with confirm_path.open(encoding="utf-8", newline="") as handle:
        threshold_seeds = sum(float(r["validation_success"]) >= .9 for r in csv.DictReader(handle))
    goal_gap = compare(goal, frozen, learned_goal, "PID", "successful")
    goal_catastrophic = sum(row["catastrophic"] for row in group(goal, frozen, learned_goal))
    cross_deltas = {split: {field: compare(tariff, split, cross, "PID", field)
                            for field in ("cost", "minutes_outside")}
                    for split in ("randomized_final_v3", "ood_final_v3")}
    base = json_file(SOURCE / "baseline_snapshot.json")["nominal_cost_delta_percent"]
    nominal_deltas = {}
    incumbent_cost = mean(r["cost"] for r in group(tariff, frozen, INCUMBENT))
    for name in sorted(nominal):
        cost = mean(r["cost"] for r in group(tariff, frozen, name))
        reference = {label: mean(r["cost"] for r in group(tariff, frozen, label))
                     for label in ("PID", "Oracle MPC")}
        changes = {label: 100 * (cost / target - 1.) for label, target in reference.items()}
        changes["difference_to_incumbent_on_same_cases"] = cost - incumbent_cost
        changes["met"] = changes["PID"] <= base["PID"] and changes["Oracle MPC"] < base["MPC (known plant)"]
        nominal_deltas[name] = changes
    archived = SOURCE / "randomized_archived_episodes.csv"
    with archived.open(newline="", encoding="utf-8") as handle:
        archived_rows = [{**row, "cost": float(row["cost"]), "minutes_outside": float(row["minutes_outside"])}
                         for row in csv.DictReader(handle) if row["supervised"] == "False"]
    archived_cross_deltas = {split: {field: compare(archived_rows, split, cross, "PID", field)
                                    for field in ("cost", "minutes_outside")}
                            for split in ("test_v2", "test_ood")}
    stress_success = compare(tariff, robust, stress, "PID", "successful")
    stress_cost = compare(tariff, robust, stress, "PID", "cost")
    with (SOURCE / "stress_500000_archived_per_seed.csv").open(newline="", encoding="utf-8") as handle:
        archive_stress = [{**row, "cost": float(row["cost"]),
                           "successful": int(row["tariff_rule_successes"]) / int(row["scenarios"])}
                          for row in csv.DictReader(handle) if row["supervised"] == "False"]
    archived_success = compare(archive_stress, "robustness", stress, "PID", "successful")
    archived_cost = compare(archive_stress, "robustness", stress, "PID", "cost")
    return {
        "T1": {"met": threshold_seeds >= 4 and goal_gap >= -.100000000001 and goal_catastrophic == 0,
               "confirmation_seeds_at_least_90_percent": threshold_seeds, "test_success_gap_fraction": goal_gap,
               "catastrophic_test_failures": goal_catastrophic},
        "T2": {"met": all(value <= 0. for deltas in (cross_deltas | archived_cross_deltas).values()
                          for value in deltas.values()),
               "final_cost_and_outside_deltas": cross_deltas,
               "archived_cost_and_outside_deltas": archived_cross_deltas},
        "T3": {"met": nominal_deltas[lock["nominal_primary_selection"]]["met"],
               "validation_selected_primary": lock["nominal_primary_selection"],
               "candidate_cost_changes_percent": nominal_deltas},
        "T4": {"met": stress_success >= 0. and stress_cost < 0. and archived_success >= 0. and archived_cost < 0.,
               "success_gap_fraction": stress_success, "cost_difference": stress_cost,
               "archived_success_gap_fraction": archived_success, "archived_cost_difference": archived_cost},
        "T5": {"met": lock["algorithm_comparison"]["training_runs"] == len(SEEDS) * len(FAMILIES["algorithms"]),
               "evidence": lock["algorithm_comparison"]},
        "T6": {"met": False, "evidence": "Legacy smoke and pilot outputs are still tracked pending retention approval. "
                                        "See size_report.csv, deletion_candidates.csv and build_verification.json."},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-readiness", action="store_true")
    mode.add_argument("--verify-published", action="store_true",
                      help="Check released files without running simulator episodes.")
    args = parser.parse_args()
    if args.verify_published:
        verify_published()
        return
    try:
        locked = preparation()
    except (OSError, ValueError) as error:
        parser.exit(2, f"Final evaluation prerequisite missing or invalid: {error}\n")
    if args.check_readiness:
        print("All full-budget selections, checkpoints and frozen input hashes are present.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    ledger_path = OUT / "evaluation_ledger.sqlite"
    if (OUT / "target_status.json").is_file() and not ledger_path.is_file():
        parser.exit(2, "This checkout has published final results and no local execution ledger. Reuse the published episode measurements.\n")
    path = OUT / "evaluation_lock.json"
    current = json.loads(json.dumps(locked))
    if path.exists():
        if json_file(path) != current:
            raise ValueError("The final evaluation is already locked to a different experiment.")
    else:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(current, handle, indent=2)
    torch.set_num_threads(1)
    ledger = EpisodeLedger(ledger_path)
    try:
        results = evaluate(current, ledger)
    finally:
        ledger.connection.close()
    rows = [*results["goal"], *results["tariff"]]
    for task, items in results.items():
        write_rows(OUT / f"{task}_episodes.csv", items)
    write_rows(OUT / "per_seed.csv", list(per_seed(rows)))
    write_rows(OUT / "paired_comparisons.csv", final_comparisons(rows))
    (OUT / "target_status.json").write_text(json.dumps(target_outcomes(results, current), indent=2) + "\n",
                                            encoding="utf-8")
    digests = {name: sha(OUT / name) for name in RELEASE_FILES}
    (OUT / "release_hashes.json").write_text(json.dumps(digests, indent=2) + "\n", encoding="utf-8")
    print(f"Final ledger contains {len(rows)} distinct controller operating points and scenarios.")


if __name__ == "__main__":
    main()
