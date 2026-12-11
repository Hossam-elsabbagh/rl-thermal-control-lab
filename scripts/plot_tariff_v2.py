"""Render v2 figures from measured validation and held-out result files."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from environment.scenarios import ROOT


def make_figures(output):
    summary = pd.read_csv(output / "controller_summary.csv")
    episodes = pd.read_csv(output / "episodes.csv")
    traces = pd.read_csv(output / "example_traces.csv")
    figure, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for axis, (safety, data) in zip(axes, summary.groupby("supervised")):
        for controller, group in data.groupby("controller"):
            axis.scatter(group["minutes_outside"], group["cost"], label=controller)
        axis.set(xlabel="Mean time outside (min)", ylabel="Mean tariff cost", title=f"Supervision {'on' if safety else 'off'}")
        axis.legend(fontsize=8)
    figure.savefig(output / "cost_comfort.png", dpi=130)
    plt.close(figure)

    nominal = traces[(traces["split"] == traces["split"].iloc[0]) & traces["supervised"]]
    figure, (temp, action, price) = plt.subplots(3, 1, sharex=True, figsize=(11, 7), layout="constrained")
    for controller, group in nominal.groupby("controller"):
        hours = group["seconds"] / 3600
        temp.plot(hours, group["temperature"], label=controller)
        action.step(hours, group["applied"], where="pre", label=controller)
    first = next(iter(nominal.groupby("controller")))[1]
    price.step((first["seconds"] - first["duration_s"]) / 3600, first["price"], where="post")
    temp.axhspan(20., 24., color="#22a58c", alpha=.1)
    temp.set(ylabel="Room (°C)")
    temp.legend(ncol=3, fontsize=8)
    action.set(ylabel="HVAC command")
    price.set(xlabel="Simulated hour", ylabel="Tariff price")
    figure.savefig(output / "example_day.png", dpi=130)
    plt.close(figure)

    failures_file = output / "failure_traces.csv"
    if failures_file.is_file():
        failures = pd.read_csv(failures_file)
        figure, axis = plt.subplots(figsize=(10, 4.5), layout="constrained")
        for (split, controller), group in failures.groupby(["split", "controller"]):
            axis.plot(group["seconds"] / 3600, group["temperature"], label=f"{split} / {controller}")
        axis.axhspan(20, 24, color="#22a58c", alpha=.1)
        axis.set(xlabel="Simulated hour", ylabel="Room (°C)")
        axis.legend(fontsize=8, ncol=2)
        figure.savefig(output / "failure_cases.png", dpi=130)
        plt.close(figure)
    return len(episodes)


def plot_learning():
    figure, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    rng = np.random.default_rng(11)
    for folder in sorted((ROOT / "models/v2").glob("tariff_*")):
        runs = []
        for path in sorted(folder.glob("seed_*/validation.jsonl")):
            record = json.loads((path.parent / "progress.json").read_text())
            if record["complete"]:
                runs.append(pd.read_json(path, lines=True).set_index("steps")["cost"])
        if len(runs) < 2:
            continue
        frame = pd.concat(runs, axis=1, join="inner")
        if frame.empty:
            continue
        values = frame.to_numpy().T
        choice = rng.integers(len(runs), size=(10_000, len(runs)))
        low, high = np.percentile(values[choice].mean(axis=1), [2.5, 97.5], axis=0)
        axis.plot(frame.index, values.mean(axis=0), label=f"{folder.name} ({len(runs)} seeds)")
        axis.fill_between(frame.index, low, high, alpha=.15)
    if axis.lines:
        axis.legend(fontsize=8)
        axis.set(xlabel="Training transitions", ylabel="Validation cost (mean and seed-bootstrap 95% CI)")
        figure.savefig(ROOT / "results/v2/learning_curves.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="Tariff results directory under results/v2")
    args = parser.parse_args()
    print(f"Rendered figures from {make_figures(ROOT / 'results/v2' / args.output)} episodes.")
    plot_learning()
