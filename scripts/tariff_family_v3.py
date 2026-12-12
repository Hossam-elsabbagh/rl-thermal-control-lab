"""Generate validation learning curves and archived test results for v3 tariff families."""
import argparse
import json
from collections import defaultdict
from statistics import mean

import matplotlib
import numpy as np
import torch

from environment.scenarios import ROOT, read_split
from scripts.evaluation import write_csv
from scripts.tariff_report_v3 import comparisons, evaluate_archived_family, per_seed, rank, selected
from scripts.train import save_json
from scripts.train_tariff_v3 import RESULTS, configuration, scenarios

matplotlib.use("Agg")
from matplotlib import pyplot as plt


FAMILIES = {
    "algorithms": ("frozen_ppo_0", "frozen_ppo_12", "frozen_ppo_24", "frozen_recurrent", "frozen_sac_24"),
    "control": ("frozen_ppo_24", "frozen_residual_ff", "frozen_bc_mpc"),
    "stress": ("stress_scheduled", "stress_lagrangian", "stress_projection"),
}


def learning_curves(variants, seeds, budget):
    groups = defaultdict(list)
    for variant in variants:
        for seed in seeds:
            folder = RESULTS / f"candidate_{budget}" / variant / f"seed_{seed}"
            path = folder / "validation.jsonl"
            records = {r["steps"]: r for r in map(json.loads, path.read_text().splitlines())}
            for step, row in records.items():
                groups[variant, step].append({"seed": seed, **row})
    rng = np.random.default_rng(431)
    for (variant, step), rows in sorted(groups.items()):
        if len(rows) != len(seeds):
            continue
        resamples = rng.integers(len(rows), size=(10_000, len(rows)))
        for metric in ("cost", "minutes_outside", "successful"):
            values = np.array([r[metric] for r in rows])
            low, high = np.percentile(values[resamples].mean(axis=1), [2.5, 97.5])
            yield {"variant": variant, "steps": step, "metric": metric, "seeds": len(rows),
                   "mean": mean(values), "ci95_low": low, "ci95_high": high,
                   "seed_min": float(values.min()), "seed_max": float(values.max())}


def plot_learning(rows, variants, path):
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout="constrained")
    labels = (("cost", "Tariff cost"), ("minutes_outside", "Minutes outside band"), ("successful", "Tariff success rate"))
    for axis, (metric, title) in zip(axes, labels):
        for name in variants:
            records = [r for r in rows if r["metric"] == metric and r["variant"] == name]
            steps = [r["steps"] for r in records]
            axis.plot(steps, [r["mean"] for r in records], label=name)
            axis.fill_between(steps, [r["ci95_low"] for r in records], [r["ci95_high"] for r in records], alpha=.13)
        axis.grid(alpha=.2)
        axis.set_ylabel(title)
    axes[0].legend(ncol=2)
    axes[-1].set_xlabel("Training transitions")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def pareto(rows, path):
    groups = defaultdict(list)
    for row in rows:
        if not row["supervised"]:
            groups[row["controller"]].append(row)
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    points = []
    for name, group in groups.items():
        x = mean(row["minutes_outside"] for row in group)
        y = mean(row["cost"] for row in group)
        points.append((x, y, name))
        ax.scatter(x, y, s=55, label=name)
    front = sorted((x, y) for x, y, name in points if not any(
        x2 <= x and y2 <= y and (x2 < x or y2 < y) for x2, y2, _ in points))
    if front:
        u, v = zip(*front)
        ax.step(u, v, where="post", color="#333333", linewidth=1)
    ax.set_xlabel("Mean minutes outside comfort band")
    ax.set_ylabel("Mean tariff cost")
    ax.grid(alpha=.2)
    ax.legend(ncol=2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    cfg = configuration()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--budget", type=int, default=cfg["full_steps"])
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    variants = FAMILIES[args.family]
    rows, _ = selected(False, args.budget, variants, cfg["seeds"])
    out = ROOT / "results/v3"
    label = f"{args.family}_{args.budget}"
    winner = rank(rows)
    save_json(out / f"{label}_selection.json", {"variant": winner, "variants": variants,
              "candidate_steps": args.budget, "seeds": cfg["seeds"], "scope": "validation only"})
    write_csv(out / f"{label}_validation_per_seed.csv", rows)
    curves = list(learning_curves(variants, cfg["seeds"], args.budget))
    write_csv(out / f"{label}_curves.csv", curves)
    plot_learning(curves, variants, out / f"{label}_curves.png")
    if args.evaluate:
        profile = "stress" if args.family == "stress" else "frozen"
        split = "robustness" if args.family == "stress" else "test"
        if args.family == "stress":
            # Evaluate the original unconstrained policy on the same stress cases.
            reference, _ = selected(False, args.budget, ["frozen_ppo_24"], cfg["seeds"])
            rows.extend(reference)
        rows = evaluate_archived_family(rows, args.budget, split, read_split(split),
                                        scenarios(profile, "validation"), jobs=args.jobs)
        write_csv(out / f"{label}_archived_episodes.csv", rows)
        write_csv(out / f"{label}_archived_per_seed.csv", list(per_seed(rows)))
        write_csv(out / f"{label}_archived_comparisons.csv", list(comparisons(rows)))
        if args.family == "stress":
            pareto(rows, out / f"{label}_archived_pareto.png")
    print(f"Validation selected {winner} for {args.family}. These are development results.")


if __name__ == "__main__":
    main()
