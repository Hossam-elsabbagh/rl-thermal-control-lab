"""Select on V6 development data and evaluate once on fresh fault scenarios."""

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
from scripts.compare_guard_v6 import OUT as GUARD_OUT, compare, released_actors, source_hash, summarize
from scripts.guarded_control_v6 import GuardConfig, GuardedActor
from scripts.recovery_control_v6 import RecoveryActor, RecoveryConfig
from scripts.v4_data import decode, distinct, generate_cases, identifiers, sha, write
from scripts.v4_residual_audit import physical_bounds


OUT = ROOT / "results/v6/recovery"
FAMILIES = ("ood", "robustness", "randomized", "test")
PRIORITY = FAMILIES[:2]
GRID = {
    "recover_light": RecoveryConfig(.25),
    "recover_medium": RecoveryConfig(.45),
    "recover_economic": RecoveryConfig(.65),
    "recover_wide": RecoveryConfig(.90),
    "recover_fast": RecoveryConfig(.55, recovery=.43, recenter=2.0),
    "recover_cautious": RecoveryConfig(.60, recovery=.14, prediction=.45),
    "recover_strong": RecoveryConfig(.60, recovery=.30, prediction=1.25, recenter=2.1),
    "hold_comparison": RecoveryConfig(.65, hold_only=True),
}


def manifest():
    path = OUT / "holdout.json"
    if path.is_file():
        return json.loads(path.read_text())
    records = {}
    for index, family in enumerate(FAMILIES):
        cases = list(generate_cases(family, 6_900_000 + index * 10_000, 144))
        if family in PRIORITY:
            for i in range(5, len(cases), 13):
                cases[i] = replace(cases[i], kind="stuck_sensor")
        rows = [asdict(case) for case in cases]
        payload = gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0)
        target = ROOT / "data" / f"{family}_recovery_v6" / "cases.json.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payload)
        records[family] = {"path": target.relative_to(ROOT).as_posix(), "sha256": sha(payload),
                           "identities": identifiers(rows)}
    groups = {f"recovery/{name}": rec["identities"] for name, rec in records.items()}
    for name in ("v4/split_manifest.json", "v6/split_manifest.json", "v6/delivery/holdout.json"):
        other = json.loads((ROOT / "results" / name).read_text())
        groups.update({f"{name}/{key}": rec["identities"] for key, rec in other.items()})
    distinct(groups)
    write(path, records)
    return records


def replay(cases, family, method, actors, config=None):
    if method == "PID":
        return evaluate(cases, "tariff", method, family)[0]
    frames = []
    for actor, recipe, seed in actors:
        if method == "Guarded V6":
            wrapped = GuardedActor(actor, recipe.forecast, config)
        elif method == "Pure V6":
            wrapped = actor
        else:
            wrapped = RecoveryActor(actor, recipe.forecast, config)
        frames.append(evaluate(cases, "tariff", method, family, seed=seed, recipe=recipe, actor=wrapped)[0])
    return pd.concat(frames, ignore_index=True)


def paired_completed(rows, left, right):
    pair = rows[rows.method.isin((left, right))]
    complete = pair.groupby(["family", "scenario"]).minutes.min()
    common = complete[complete >= 1440 - 1e-7].reset_index()[["family", "scenario"]]
    return pair.merge(common, on=["family", "scenario"])


def development_scores(rows):
    stats = summarize(rows).set_index(["method", "family"])
    pid = stats.loc["PID"]
    guard = stats.loc["Guarded V6"]
    totals = []
    for method in stats.index.unique("method"):
        if method in ("PID", "Guarded V6"):
            continue
        point = stats.loc[method]
        bills = summarize(paired_completed(rows, method, "PID")).set_index(["method", "family"]).cost
        costs = (point.cost - pid.cost).reindex(PRIORITY)
        complete_costs = (bills.loc[method] - bills.loc["PID"]).reindex(PRIORITY)
        excess = max(0., costs.max(), complete_costs.max())
        stops = (point.catastrophic - guard.catastrophic).loc[list(PRIORITY)].mean()
        comfort = (point.outside - guard.outside).loc[list(PRIORITY)].mean()
        success = (point.success - guard.success).loc[list(PRIORITY)].mean()
        value = 220. * stops + .12 * comfort - 40. * success + .20 * costs.mean()
        totals.append(dict(candidate=method, cost_qualified=bool(excess <= 1e-9),
                           maximum_cost_over_pid=float(excess), score=float(value),
                           ood_cost_delta=float(costs["ood"]), stress_cost_delta=float(costs["robustness"]),
                           ood_complete_delta=float(complete_costs["ood"]),
                           stress_complete_delta=float(complete_costs["robustness"])))
    return sorted(totals, key=lambda row: (not row["cost_qualified"],
                                          row["maximum_cost_over_pid"], row["score"], row["candidate"]))


def guard_config():
    return GuardConfig(**json.loads((GUARD_OUT / "selection.json").read_text())["config"])


def select():
    manifest()
    path = OUT / "selection.json"
    if path.exists():
        raise FileExistsError(path)
    actors = released_actors()
    guard = guard_config()
    screen = []
    for family in PRIORITY:
        cases = load(family, "a")
        for name, config in {"PID": None, "Guarded V6": guard, **GRID}.items():
            screen.append(replay(cases, family, name, actors[:2], config))
        print(f"Screened validation A: {family}", flush=True)
    screen = pd.concat(screen, ignore_index=True)
    rank = development_scores(screen)
    summarize(screen).to_csv(OUT / "screen_a.csv", index=False)
    pd.DataFrame(rank).to_csv(OUT / "screen_rank.csv", index=False)
    chosen = {row["candidate"]: GRID[row["candidate"]] for row in rank[:4]}
    validation = []
    for family in PRIORITY:
        cases = load(family, "b")
        for name, config in {"PID": None, "Guarded V6": guard, **chosen}.items():
            validation.append(replay(cases, family, name, actors, config))
        print(f"Confirmed validation B: {family}", flush=True)
    validation = pd.concat(validation, ignore_index=True)
    confirmed = development_scores(validation)
    decision = confirmed[0]
    summarize(validation).to_csv(OUT / "validation_b.csv", index=False)
    compare(validation.rename(columns={"method": "source_method"}).assign(method=lambda d:
        d.source_method.replace({"Guarded V6": "Previous Guard", decision["candidate"]: "Guarded V6"}))
        ).to_csv(OUT / "validation_b_paired.csv", index=False)
    write(path, {"chosen": decision["candidate"], "passes_development_budget": decision["cost_qualified"],
                 "config": asdict(GRID[decision["candidate"]]), "validation_ranking": confirmed,
                 "controller_sha256": source_hash(ROOT / "scripts/recovery_control_v6.py"),
                 "protocol_sha256": source_hash(ROOT / "scripts/compare_recovery_v6.py"),
                 "holdout_sha256": source_hash(OUT / "holdout.json")})
    print(f"Locked {decision['candidate']}", flush=True)


def assess():
    selection = json.loads((OUT / "selection.json").read_text())
    for key, path in {"controller": ROOT / "scripts/recovery_control_v6.py",
                      "protocol": ROOT / "scripts/compare_recovery_v6.py",
                      "holdout": OUT / "holdout.json"}.items():
        if selection[f"{key}_sha256"] != source_hash(path):
            raise ValueError(f"Locked {key} changed")
    records = manifest()
    actors, guard = released_actors(), guard_config()
    with (OUT / "holdout.started").open("x", encoding="utf8") as marker:
        marker.write(f"Locked {selection['chosen']} before reading fresh scenarios\n")
    results = []
    for family, record in records.items():
        blob = (ROOT / record["path"]).read_bytes()
        if sha(blob) != record["sha256"]:
            raise ValueError(f"Holdout changed: {family}")
        cases = decode(blob)
        reference = physical_bounds(Bank(cases)).drop(columns="kind")
        for method, config in (("PID", None), ("Guarded V6", guard), ("Pure V6", None),
                               ("Recovery V6", RecoveryConfig(**selection["config"]))):
            results.append(replay(cases, family, method, actors, config).merge(reference, on="scenario"))
        print(f"Evaluated holdout: {family}", flush=True)
    frame = pd.concat(results, ignore_index=True)
    frame["uncertified_shutdown"] = frame.catastrophic & ~frame.forced_shutdown
    with (OUT / "episodes.csv.gz").open("xb") as stream:
        stream.write(gzip.compress(frame.to_csv(index=False).encode(), mtime=0))
    summarize(frame).to_csv(OUT / "summary.csv", index=False)
    pairwise = frame.assign(method=frame.method.replace({"Guarded V6": "Previous Guard", "Recovery V6": "Guarded V6"}))
    compare(pairwise).replace({"Previous Guard": "Guarded V6"}).to_csv(OUT / "paired.csv", index=False)
    completed = pd.concat([summarize(paired_completed(frame, "Recovery V6", reference)).assign(reference=reference)
                           for reference in ("PID", "Guarded V6")])
    completed.to_csv(OUT / "completed_days.csv", index=False)
    frame.groupby(["family", "method", "seed"], as_index=False).agg(
        success=("success", "mean"), cost=("cost", "mean"), outside=("outside", "mean"),
        shutdowns=("catastrophic", "sum"), uncertified_shutdowns=("uncertified_shutdown", "sum")
    ).to_csv(OUT / "per_seed.csv", index=False)
    frame.groupby(["family", "method", "kind"], as_index=False).agg(
        runs=("scenario", "size"), success=("success", "mean"), shutdowns=("catastrophic", "sum"),
        physical_shutdowns=("forced_shutdown", "sum"), uncertified_shutdowns=("uncertified_shutdown", "sum"),
        outside=("outside", "mean"), cost=("cost", "mean")
    ).to_csv(OUT / "by_stress.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "holdout"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    (select if args.stage == "select" else assess)()


if __name__ == "__main__":
    main()
