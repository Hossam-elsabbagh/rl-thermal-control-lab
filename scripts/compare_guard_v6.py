"""Select a tariff feedback guard and compare it with the released actors on fresh cases."""

import argparse
from dataclasses import asdict, replace
import gzip
import json

import numpy as np
import pandas as pd
import torch

from environment.batch_v4 import Bank
from pure_v6.data import FAMILIES, ROOT, load
from pure_v6.evaluation import evaluate, load_actor
from pure_v6.final import verify_lock
from scripts.evidence_v3 import holm
from scripts.guarded_control_v6 import GuardConfig, GuardedActor
from scripts.paired_statistics import signed_rank
from scripts.v4_data import decode, distinct, generate_cases, identifiers, sha, write
from scripts.v4_residual_audit import physical_bounds


OUT = ROOT / "results/v6/delivery"
METRICS = ["success", "study", "outside", "mae", "catastrophic", "cost"]
GRID = {
    "center": GuardConfig(.65, 1.2, .22, .8),
    "balanced": GuardConfig(.8, 1.4, .18, .8, .45),
    "setback": GuardConfig(.75, 1.3, .16, 1.0, .85),
    "economy": GuardConfig(.9, 1.5, .15, 1.15, 1.2),
    "tight": GuardConfig(1.05, 1.6, .10, .7, .35),
    "strong_setback": GuardConfig(1.05, 1.6, .12, 1.1, 1.1),
    "soft": GuardConfig(.50, 1.0, .35, 1.0, .9),
    "pid_light": GuardConfig(.35, .5, .10, .5, .15, .15, True),
    "pid_moderate": GuardConfig(.35, .5, .18, .7, .35, .10, True),
    "pid_economy": GuardConfig(.35, .5, .22, .75, .55, .14, True),
    "pid_recovery": GuardConfig(.35, .5, .13, .65, .30, .3, True),
    "pid_damped": GuardConfig(.30, .47, .15, .65, .45, .22, True),
}


def frozen_cases(family):
    index = FAMILIES.index(family)
    cases = list(generate_cases(family, 6_750_000 + index * 10_000, 120))
    if family in ("ood", "robustness"):
        for i in range(4, len(cases), 13):
            cases[i] = replace(cases[i], kind="stuck_sensor")
    return [asdict(case) for case in cases]


def freeze():
    path = OUT / "holdout.json"
    if path.is_file():
        return json.loads(path.read_text())
    manifest = {}
    for family in FAMILIES:
        rows = frozen_cases(family)
        payload = gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0)
        target = ROOT / "data" / f"{family}_delivery_v6" / "cases.json.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payload)
        manifest[family] = {"path": target.relative_to(ROOT).as_posix(), "sha256": sha(payload),
                            "identities": identifiers(rows)}
    identities = {family: record["identities"] for family, record in manifest.items()}
    for version in (4, 6):
        old = json.loads((ROOT / f"results/v{version}/split_manifest.json").read_text())
        identities.update({name: record["identities"] for name, record in old.items()})
    distinct(identities)
    write(path, manifest)
    return manifest


def released_actors():
    selected = verify_lock()["selected"]["tariff"]["runs"]
    return [load_actor(ROOT / run["model"]) for run in selected]


def replay(cases, family, method, actors, config=None):
    if method in ("PID", "Nominal MPC"):
        return evaluate(cases, "tariff", method, family)[0]
    return pd.concat([
        evaluate(cases, "tariff", method, family, seed=seed, recipe=recipe,
                 actor=GuardedActor(actor, recipe.forecast, config) if config else actor)[0]
        for actor, recipe, seed in actors
    ], ignore_index=True)


def summarize(frame):
    return frame.groupby(["family", "method"], as_index=False).agg(
        **{metric: (metric, "mean") for metric in METRICS},
        episodes=("scenario", "size"), shutdowns=("catastrophic", "sum"))


def select():
    freeze()
    path = OUT / "selection.json"
    if path.exists():
        raise FileExistsError(path)
    actors = released_actors()
    frames = []
    for family in FAMILIES:
        cases = load(family, "a")
        for name, config in {"Pure V6": None, "PID": None, **GRID}.items():
            frames.append(replay(cases, family, name, actors, config))
        print(f"Completed validation A: {family}", flush=True)
    summary = summarize(pd.concat(frames))
    summary.to_csv(OUT / "validation_a.csv", index=False)
    ref = summary[summary.method == "Pure V6"].set_index("family")
    rank = []
    for name in GRID:
        guard = summary[summary.method == name].set_index("family")
        priority = ["ood", "robustness"]
        delta = guard[METRICS] - ref[METRICS]
        # Penalize excess shutdown and comfort loss before rewarding cost reduction.
        score = (100 * delta.loc[priority, "success"].mean()
                 - 175 * delta.loc[priority, "catastrophic"].mean()
                 - .20 * delta.loc[priority, "outside"].mean()
                 - .8 * delta["cost"].mean()
                 + 15 * delta.loc[priority, "study"].mean())
        rank.append({"candidate": name, "score": float(score)})
    rank.sort(key=lambda row: (-row["score"], row["candidate"]))
    chosen = rank[0]["candidate"]
    write(path, {"chosen": chosen, "config": asdict(GRID[chosen]), "ranking": rank,
                 "controller_sha256": source_hash(), "protocol_sha256": source_hash(__file__),
                 "selection_split": "V6 validation A", "actor_training": "unchanged"})
    print(f"Selected {chosen}", flush=True)


def source_hash(path=None):
    from pathlib import Path
    path = Path(path) if path else ROOT / "scripts/guarded_control_v6.py"
    return sha(path.read_bytes().replace(b"\r\n", b"\n"))


def compare(frame):
    result = []
    for family, family_rows in frame.groupby("family"):
        candidate = family_rows[family_rows.method == "Guarded V6"].groupby("scenario")[METRICS].mean()
        for name, rows in family_rows[family_rows.method != "Guarded V6"].groupby("method"):
            baseline = rows.groupby("scenario")[METRICS].mean()
            if not candidate.index.equals(baseline.index):
                raise ValueError("Scenario pairs differ")
            rng = np.random.default_rng(612)
            samples = rng.integers(len(candidate), size=(10000, len(candidate)))
            for metric in METRICS:
                difference = (candidate[metric] - baseline[metric]).to_numpy()
                low, high = np.percentile(difference[samples].mean(axis=1), [2.5, 97.5])
                result.append(dict(family=family, reference=name, metric=metric, scenarios=len(candidate),
                                   difference=difference.mean(), low95=low, high95=high,
                                   **signed_rank(difference)))
    for row, p in zip(result, holm([row["p"] for row in result]), strict=True):
        row["holm"] = p
    return pd.DataFrame(result)


def assess(stage):
    selection = json.loads((OUT / "selection.json").read_text())
    if selection["controller_sha256"] != source_hash() or selection["protocol_sha256"] != source_hash(__file__):
        raise ValueError("Selected protocol changed")
    config = GuardConfig(**selection["config"])
    actors = released_actors()
    manifest = freeze()
    if stage == "holdout":
        with (OUT / "holdout.started").open("x", encoding="utf-8") as receipt:
            receipt.write(f"Guard locked to {selection['chosen']} before holdout evaluation\n")
    outcomes, physical = [], []
    for family in FAMILIES:
        if stage == "holdout":
            record = manifest[family]
            blob = (ROOT / record["path"]).read_bytes()
            if sha(blob) != record["sha256"]:
                raise ValueError(f"Holdout changed: {family}")
            cases = decode(blob)
            physical.append(physical_bounds(Bank(cases)).assign(family=family))
        else:
            cases = load(family, "b")
        for method in ("Pure V6", "Guarded V6", "PID", "Nominal MPC"):
            outcomes.append(replay(cases, family, method, actors, config if method == "Guarded V6" else None))
        print(f"Completed {stage}: {family}", flush=True)
    result = pd.concat(outcomes, ignore_index=True)
    summarize(result).to_csv(OUT / f"{stage}_summary.csv", index=False)
    compare(result).to_csv(OUT / f"{stage}_paired.csv", index=False)
    if stage == "holdout":
        with (OUT / "holdout_episodes.csv.gz").open("xb") as stream:
            stream.write(gzip.compress(result.to_csv(index=False).encode(), mtime=0))
        result.groupby(["family", "method", "seed"], as_index=False)[METRICS].mean().to_csv(
            OUT / "holdout_per_seed.csv", index=False)
        result.groupby(["family", "method", "kind"], as_index=False)[METRICS].agg(
            ["mean", "size"]).to_csv(OUT / "holdout_by_stress.csv")
        pd.concat(physical, ignore_index=True).to_csv(OUT / "holdout_capacity.csv", index=False)
        complete = result[result.minutes >= 1440 - 1e-7]
        common = complete.groupby(["family", "scenario"]).size()
        target = result.groupby(["family", "scenario"]).size()
        common = common[common.eq(target)].reset_index()[["family", "scenario"]]
        summarize(complete.merge(common, on=["family", "scenario"])).to_csv(
            OUT / "holdout_completed_days.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "select", "validation_b", "holdout"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "freeze":
        freeze()
    elif args.stage == "select":
        select()
    else:
        assess(args.stage)


if __name__ == "__main__":
    main()
