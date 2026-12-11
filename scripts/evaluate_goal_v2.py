"""Compare validation-selected corrected goal policies on untouched splits."""
import argparse
import json
from itertools import product

import numpy as np
import torch

from environment.scenarios import ROOT, read_split
from environment.temperature_env import FIXED_GOAL, FIXED_GOAL_VARIANT
from scripts.evaluation import BASELINES, simulate, write_csv
from scripts.train import load_best, load_record, settings


def summarize(frame, rng):
    # Independently resample the held-out cases; each case keeps its seed replicates.
    cases = list(dict.fromkeys(row["scenario"] for row in frame))
    groups = [[row for row in frame if row["scenario"] == case] for case in cases]
    selected = rng.integers(len(cases), size=(10_000, len(cases)))
    stats = {}
    for metric in ("success", "minutes_to_goal", "kwh", "minutes_outside", "violations"):
        counts = np.array([sum(row[metric] is not None for row in group) for group in groups])
        totals = np.array([sum(row[metric] or 0 for row in group) for group in groups])
        bootstrap_counts = counts[selected].sum(axis=1)
        valid = bootstrap_counts > 0
        samples = totals[selected].sum(axis=1)[valid] / bootstrap_counts[valid]
        stats[metric] = {
            "estimate": float(totals.sum() / counts.sum()) if counts.sum() else None,
            "ci95": np.percentile(samples, [2.5, 97.5]).tolist() if len(samples) else None,
            "n": int(counts.sum()),
        }
    return stats


def run(smoke=False):
    torch.set_num_threads(1)
    base = ROOT / ("models/v2/smoke" if smoke else "models/v2") / FIXED_GOAL_VARIANT
    seeds = [11] if smoke else settings()["seeds"]
    policies = []
    for seed in seeds:
        folder = base / f"seed_{seed}"
        record = load_record(folder)
        assert record["complete"] and record["steps"] == (4000 if smoke else 500_000)
        policies.append(("PPO", seed, load_best(folder), record["best"]))
    params = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    controllers = [(name, None, factory(**params[name]), None) for name, factory in BASELINES.items()] + policies
    output = ROOT / "results/v2" / ("goal_smoke" if smoke else "goal_challenge")
    rows = []
    for split, supervised in product(("test", "robustness"), (False, True)):
        cases = read_split(split)
        if smoke:
            cases = cases[:2]
        for (name, seed, policy, checkpoint), scenario in product(controllers, cases):
            trace, metrics = simulate(policy, scenario, supervised, None, goal=FIXED_GOAL)
            rows.append({
                "split": split, "scenario": scenario.identifier,
                "supervised": supervised, "controller": name, "seed": seed, "checkpoint": checkpoint,
                "success": metrics["goal_reached"], "minutes_to_goal": metrics["minutes_to_goal"],
                "kwh": metrics["kwh"], "minutes_outside": metrics["minutes_outside"],
                "violations": metrics["violation_count"], "end_reason": trace[-1]["end_reason"],
            })
    write_csv(output / "episodes.csv", rows)
    rng = np.random.default_rng(20261211)
    summaries = []
    for split, supervised, controller in dict.fromkeys((r["split"], r["supervised"], r["controller"]) for r in rows):
        group = [row for row in rows if (row["split"], row["supervised"], row["controller"]) ==
                 (split, supervised, controller)]
        per_seed = [{"seed": seed, "wins": sum(r["success"] for r in group if r["seed"] == seed),
                     "episodes": sum(r["seed"] == seed for r in group)}
                    for seed in dict.fromkeys(r["seed"] for r in group)]
        summaries.append({"split": split, "supervised": supervised, "controller": controller,
                          "per_seed": per_seed, **summarize(group, rng)})
    (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} episodes and {len(summaries)} scenario-bootstrap summaries in {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
