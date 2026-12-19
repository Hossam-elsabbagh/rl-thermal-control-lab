"""Select a V6 comfort controller under shutdown and PID bill constraints."""

import argparse
from dataclasses import asdict, replace
import gzip
import json

import numpy as np
import pandas as pd
import torch

from environment.batch_v4 import Bank
from pure_v6.data import ROOT, load
from pure_v6.evaluation import evaluate
from pure_v6.final import verify_lock
from scripts.compare_guard_v6 import compare, released_actors, source_hash, summarize
from scripts.compare_recovery_v6 import OUT as RECOVERY_OUT, guard_config, paired_completed, replay
from scripts.comfort_control_v6 import ComfortActor, ComfortConfig
from scripts.recovery_control_v6 import RecoveryConfig
from scripts.compare_comfort_v6 import OUT as COMFORT_OUT
from scripts.v4_data import decode, distinct, generate_cases, identifiers, sha, write
from scripts.v4_residual_audit import physical_bounds


OUT = ROOT / "results/v6/comfort_parity"
FAMILIES = ("ood", "robustness", "randomized", "test")
PRIORITY = FAMILIES[:2]
CANDIDATE = "Comfort Parity"
GRID = {
    "center": ComfortConfig(.04, lead=1.4, correction=.28, fault_mix=.28, residual=.035),
    "quiet_center": ComfortConfig(.08, lead=1.5, correction=.28, fault_mix=.20, filter_weight=.6, residual=.04),
    "fast_center": ComfortConfig(.10, lead=2.15, correction=.32, boundary=1.0, fault_mix=.32, residual=.04),
    "reserve_center": ComfortConfig(.14, lead=2.2, correction=.40, boundary=.85, fault_mix=.36, residual=.04),
    "smooth_balance": ComfortConfig(.13, lead=1.4, correction=.26, fault_mix=.6, filter_weight=.52, residual=.035),
    "low_model": ComfortConfig(.12, lead=1.8, correction=.30, model_mix=.08, fault_mix=.25, residual=.03),
    "quick_fault": ComfortConfig(.15, lead=1.9, correction=.30, fault_mix=.80, residual=.04),
    "early_economy": ComfortConfig(.20, lead=2.6, correction=.40, boundary=.92, fault_mix=.40, residual=.055),
}


def manifest():
    path = OUT / "holdout.json"
    if path.is_file():
        return json.loads(path.read_text())
    records = {}
    for index, family in enumerate(FAMILIES):
        count = 384 if family in PRIORITY else 96
        cases = list(generate_cases(family, 7_820_000 + index * 10_000, count))
        if family in PRIORITY:
            for i in range(7, len(cases), 13):
                cases[i] = replace(cases[i], kind="stuck_sensor")
        rows = [asdict(case) for case in cases]
        payload = gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0)
        target = ROOT / "data" / f"{family}_comfort_parity_v6" / "cases.json.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payload)
        records[family] = {"path": target.relative_to(ROOT).as_posix(), "sha256": sha(payload),
                           "identities": identifiers(rows)}
    groups = {f"comfort/{name}": rec["identities"] for name, rec in records.items()}
    for name in ("v4/split_manifest.json", "v6/split_manifest.json", "v6/delivery/holdout.json",
                 "v6/recovery/holdout.json", "v6/comfort/holdout.json", "v6/comfort_followup/holdout.json"):
        other = json.loads((ROOT / "results" / name).read_text())
        groups.update({f"{name}/{key}": rec["identities"] for key, rec in other.items()})
    distinct(groups)
    write(path, records)
    return records


def previous_configs():
    settings = json.loads((RECOVERY_OUT / "selection.json").read_text())["config"]
    comfort = json.loads((COMFORT_OUT / "selection.json").read_text())["config"]
    follow = json.loads((ROOT / "results/v6/comfort_followup/selection.json").read_text())["config"]
    return {"Comfort Follow-up": ComfortConfig(**follow), "PID": None, "Guarded V6": guard_config(), "Recovery V6": RecoveryConfig(**settings),
            "Comfort V6": ComfortConfig(**comfort)}


def trial(cases, family, method, actors, config):
    if not isinstance(config, ComfortConfig):
        return replay(cases, family, method, actors, config)
    return pd.concat([
        evaluate(cases, "tariff", method, family, seed=seed, recipe=recipe,
                 actor=ComfortActor(actor, recipe.forecast, config))[0]
        for actor, recipe, seed in actors
    ], ignore_index=True)


def score(rows, methods):
    stats = summarize(rows).set_index(["method", "family"])
    pid, prior, guard = (stats.loc[name].loc[list(PRIORITY)] for name in
                        ("PID", "Comfort Follow-up", "Guarded V6"))
    ranked = []
    for method in methods:
        point = stats.loc[method].loc[list(PRIORITY)]
        complete = summarize(paired_completed(rows, method, "PID")).set_index(["method", "family"]).cost
        gain = point.success - prior.success
        gain_guard = point.success - guard.success
        stops = point.catastrophic - prior.catastrophic
        cost = point.cost - pid.cost
        complete_cost = complete.loc[method] - complete.loc["PID"]
        prior_complete = summarize(paired_completed(rows, method, "Comfort Follow-up")).set_index(["method", "family"]).cost
        excess_cost = max(0., cost.max(), complete_cost.max(), (point.cost - prior.cost).max(),
                          (prior_complete.loc[method] - prior_complete.loc["Comfort Follow-up"]).max())
        excess_stops = max(0., stops.max())
        qualified = excess_cost <= 1e-9 and excess_stops <= 1e-9
        ranked.append(dict(candidate=method, qualified=bool(qualified),
                           parity=bool((point.success >= pid.success).all()),
                           min_vs_pid=float((point.success - pid.success).min()),
                           improves_both=bool((gain > 0).all()),
                           min_gain=float(gain.min()), mean_gain=float(gain.mean()),
                           mean_gain_vs_guard=float(gain_guard.mean()),
                           mean_outside_delta=float((point.outside - prior.outside).mean()),
                           excess_cost=float(excess_cost), excess_shutdown_rate=float(excess_stops),
                           ood_gain=float(gain["ood"]), stress_gain=float(gain["robustness"]),
                           ood_cost_delta=float(cost["ood"]), stress_cost_delta=float(cost["robustness"]),
                           ood_completed_cost_delta=float(complete_cost["ood"]),
                           stress_completed_cost_delta=float(complete_cost["robustness"])))
    # Require both budgets. Maximize the weaker family improvement first.
    return sorted(ranked, key=lambda row: (not row["qualified"], row["excess_shutdown_rate"], row["excess_cost"],
                                          -row["min_vs_pid"], -row["min_gain"], -row["mean_gain"],
                                          row["mean_outside_delta"], row["candidate"]))


def hashes():
    return {name: source_hash(path) for name, path in {
        "controller": ROOT / "scripts/comfort_control_v6.py",
        "protocol": ROOT / "scripts/comfort_parity_v6.py",
        "holdout": OUT / "holdout.json",
    }.items()} | {f"actor_{run['seed']}": sha((ROOT / run["model"]).read_bytes())
                 for run in verify_lock()["selected"]["tariff"]["runs"]}


def select():
    manifest()
    path = OUT / "selection.json"
    if path.exists():
        raise FileExistsError(path)
    actors, references = released_actors(), previous_configs()
    candidates = GRID
    for stage, count in (("a", 2), ("b", len(actors))):
        result = []
        for family in PRIORITY:
            cases = load(family, stage)
            for method, config in (references | candidates).items():
                result.append(trial(cases, family, method, actors[:count], config))
            print(f"Completed validation {stage.upper()}: {family}", flush=True)
        rows = pd.concat(result, ignore_index=True)
        ranked = score(rows, candidates)
        summarize(rows).to_csv(OUT / f"validation_{stage}.csv", index=False)
        pd.DataFrame(ranked).to_csv(OUT / f"rank_{stage}.csv", index=False)
        if stage == "a":
            candidates = {row["candidate"]: GRID[row["candidate"]] for row in ranked[:5]}
    selected = ranked[0]
    # Quantify paired development variability at the frozen holdout size.
    precision = {}
    for family in PRIORITY:
        pairs = rows[rows.family == family].groupby(["scenario", "method"]).cost.mean().unstack()
        spread = float((pairs[selected["candidate"]] - pairs["PID"]).std())
        precision[family] = {"development_paired_cost_sd": spread,
                             "projected_one_sided_95_halfwidth": 1.645 * spread / np.sqrt(384)}
    write(path, {"chosen": selected["candidate"], "config": asdict(GRID[selected["candidate"]]),
                 "validation_decision": selected, "precision": precision, "hashes": hashes()})
    print(f"Locked {selected['candidate']}", flush=True)


def paired(frame):
    # The delivery comparison helper uses Guarded V6 as its focal label.
    tagged = frame.assign(method=frame.method.replace({"Guarded V6": "Original guard", CANDIDATE: "Guarded V6"}))
    return compare(tagged).replace({"Original guard": "Guarded V6"})


def assess():
    selected = json.loads((OUT / "selection.json").read_text())
    if hashes() != selected["hashes"]:
        raise ValueError("The locked inputs changed")
    records = manifest()
    actors = released_actors()
    configs = previous_configs() | {CANDIDATE: ComfortConfig(**selected["config"])}
    with (OUT / "holdout.started").open("x", encoding="utf8") as marker:
        marker.write(f"Locked {selected['chosen']} before reading the holdout\n")
    results = []
    for family, record in records.items():
        blob = (ROOT / record["path"]).read_bytes()
        if sha(blob) != record["sha256"]:
            raise ValueError(f"Holdout changed: {family}")
        cases = decode(blob)
        bounds = physical_bounds(Bank(cases)).drop(columns="kind")
        for method, config in configs.items():
            results.append(trial(cases, family, method, actors, config).merge(bounds, on="scenario"))
        print(f"Evaluated holdout: {family}", flush=True)
    frame = pd.concat(results, ignore_index=True)
    frame["uncertified_shutdown"] = frame.catastrophic & ~frame.forced_shutdown
    with (OUT / "episodes.csv.gz").open("xb") as stream:
        stream.write(gzip.compress(frame.to_csv(index=False).encode(), mtime=0))
    summarize(frame).to_csv(OUT / "summary.csv", index=False)
    paired(frame).to_csv(OUT / "paired.csv", index=False)
    comparison = pd.concat([summarize(paired_completed(frame, CANDIDATE, ref)).assign(reference=ref)
                            for ref in configs if ref != CANDIDATE], ignore_index=True)
    comparison.to_csv(OUT / "completed_days.csv", index=False)
    bounds = []
    for label, data in (("all", frame), ("completed", paired_completed(frame, CANDIDATE, "PID"))):
        for family in PRIORITY:
            batch = data[(data.family == family) & data.method.isin([CANDIDATE, "PID"])]
            costs = batch.groupby(["scenario", "method"]).cost.mean().unstack()
            delta = (costs[CANDIDATE] - costs["PID"]).to_numpy()
            rng = np.random.default_rng(749)
            draws = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
            upper = float(np.quantile(draws, .95))
            bounds.append(dict(family=family, sample=label, scenarios=len(delta),
                               difference=float(delta.mean()), upper95=upper,
                               status="met" if upper <= 0 else ("missed" if delta.mean() > 0 else "inconclusive")))
    pd.DataFrame(bounds).to_csv(OUT / "cost_bounds.csv", index=False)
    write(OUT / "decision.json", score(frame[frame.family.isin(PRIORITY)], [CANDIDATE])[0])
    frame.groupby(["family", "method", "seed"], as_index=False).agg(
        success=("success", "mean"), cost=("cost", "mean"), outside=("outside", "mean"),
        shutdowns=("catastrophic", "sum"), uncertified_shutdowns=("uncertified_shutdown", "sum")
    ).to_csv(OUT / "per_seed.csv", index=False)
    frame.groupby(["family", "method", "kind"], as_index=False).agg(
        episodes=("scenario", "size"), success=("success", "mean"),
        outside=("outside", "mean"), shutdowns=("catastrophic", "sum"),
        forced=("forced_shutdown", "sum"), cost=("cost", "mean")
    ).to_csv(OUT / "by_stress.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "holdout"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    (select if args.stage == "select" else assess)()


if __name__ == "__main__":
    main()
