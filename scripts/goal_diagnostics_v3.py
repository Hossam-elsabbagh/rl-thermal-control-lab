"""Recover archived training diagnostics and replay supervisor interventions."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import matplotlib
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from controllers.ppo_controller import PPOController
from environment.scenarios import ROOT, read_split
from environment.temperature_env import FIXED_GOAL
from scripts.evaluation import simulate

matplotlib.use("Agg")
from matplotlib import pyplot as plt


OUT = ROOT / "results/v3"
ARCHIVE = ROOT / "models/v2/goal_reward_fixed"
TAGS = {"train/value_loss": "value_loss", "train/explained_variance": "explained_variance",
        "train/entropy_loss": "entropy_loss", "train/std": "action_std"}


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def diagnostics(seed, archive=ARCHIVE):
    directory = archive / f"seed_{seed}"
    val = {row["steps"]: row["goal_success_rate"] for row in jsonl(directory / "validation.jsonl")}
    logs = sorted(directory.glob("tensorboard/*/events*"))
    episode_file = directory / "episodes.jsonl"
    if not logs or not episode_file.exists():
        raise FileNotFoundError(f"Archived TensorBoard events and episodes.jsonl needed in {directory}")
    episodes = jsonl(episode_file)
    rows = {}
    for path in logs:
        accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
        for tag, name in TAGS.items():
            for event in accumulator.Scalars(tag):
                row = rows.setdefault(event.step, dict.fromkeys(TAGS.values()))
                row[name] = event.value if np.isfinite(event.value) else None
    previous_step = 0
    episode_index = 0
    for step, metrics in sorted(rows.items()):
        bucket = []
        rate = []
        while episode_index < len(episodes) and episodes[episode_index]["steps"] <= step:
            episode = episodes[episode_index]
            if episode["steps"] > previous_step:
                bucket.append(episode["r"])
                rate.append(episode["r"] / episode["l"])
            episode_index += 1
        previous_step = step
        yield {"seed": seed, "steps": step, **metrics,
               "validation_success_rate": val.get(step), "completed_episodes": len(bucket),
               "episode_return_p10": np.quantile(bucket, .1) if bucket else None,
               "episode_return_median": np.median(bucket) if bucket else None,
               "episode_return_p90": np.quantile(bucket, .9) if bucket else None,
               "mean_raw_reward_per_decision_in_completed_episodes": np.mean(rate) if rate else None}


def plot(rows, path):
    properties = (("value_loss", "Value loss"), ("explained_variance", "Explained variance"),
                  ("action_std", "Action standard deviation"), ("entropy_loss", "Entropy loss"),
                  ("episode_return_median", "Median raw episode return"),
                  ("validation_success_rate", "Validation goal success fraction"))
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True, layout="constrained")
    for (key, label), ax in zip(properties, axes.flat):
        for seed in sorted({row["seed"] for row in rows}):
            points = [(row["steps"], row[key]) for row in rows if row["seed"] == seed and row[key] is not None]
            ax.plot(*zip(*points), label=str(seed), linewidth=1, alpha=.8)
        ax.set_title(label)
        ax.grid(alpha=.2)
    axes[0, 0].set_yscale("symlog", linthresh=1.)
    axes[0, 0].legend(title="Seed", ncol=3)
    axes[-1, 0].set_xlabel("Training transitions")
    axes[-1, 1].set_xlabel("Training transitions")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def supervisor_audit(seeds, archive=ARCHIVE):
    for seed in seeds:
        run = archive / f"seed_{seed}"
        checkpoint = json.loads((run / "progress.json").read_text())["best"]
        policy = PPOController.load(run / checkpoint)
        try:
            for case in read_split("test"):
                raw_trace, raw = simulate(policy, case, False, None, goal=FIXED_GOAL, task="goal")
                trace, supervised = simulate(policy, case, True, None, goal=FIXED_GOAL, task="goal")
                reasons = Counter(row["override_reason"] for row in trace if row["safety_override"])
                cutoff = raw_trace[-1]["seconds"]
                extended = sum(row["energy_kwh"] * max(0., min(row["duration_s"], row["seconds"] - cutoff))
                               / row["duration_s"] for row in trace if row["duration_s"] > 0)
                yield {"seed": seed, "scenario": case.identifier, "checkpoint": checkpoint,
                       "unsupervised_end": raw_trace[-1]["end_reason"], "supervised_end": trace[-1]["end_reason"],
                       "unsupervised_minutes": 60 * raw["hours"], "supervised_minutes": 60 * supervised["hours"],
                       "unsupervised_kwh": raw["kwh"], "supervised_kwh": supervised["kwh"],
                       "supervised_kwh_after_original_end": extended,
                       "kwh_on_override_steps": sum(row["energy_kwh"] for row in trace if row["safety_override"]),
                       "measured_band_breach_steps": reasons["measured_band_breach"],
                       "invalid_sensor_steps": reasons["invalid_sensor"]}
        finally:
            policy.normalization.close()


def build_summary(rows, replay, seeds):
    metrics = ("unsupervised_minutes", "supervised_minutes", "unsupervised_kwh",
               "supervised_kwh", "supervised_kwh_after_original_end", "kwh_on_override_steps")
    training = {}
    for seed in seeds:
        full = [row for row in rows if row["seed"] == seed]
        tail = [row for row in full if row["steps"] >= 400_000]
        columns = ("value_loss", "explained_variance", "action_std", "entropy_loss", "episode_return_median")
        training[seed] = {
            "peak_validation_success": max(row["validation_success_rate"] for row in full
                                           if row["validation_success_rate"] is not None),
            "median_last_100k": {name: median(row[name] for row in tail if row[name] is not None)
                                 for name in columns},
        }
    return {"training_rows": len(rows), "training_per_seed": training, "replay_pairs": len(replay),
            "unsupervised_end": Counter(row["unsupervised_end"] for row in replay),
            "supervised_end": Counter(row["supervised_end"] for row in replay),
            "means": {name: mean(row[name] for row in replay) for name in metrics},
            "override_steps": {name: sum(row[name] for row in replay)
                               for name in ("measured_band_breach_steps", "invalid_sensor_steps")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE,
                        help="Alternate location of archived checkpoints and their raw training logs.")
    args = parser.parse_args()
    seeds = json.loads((ROOT / "config/training_v2.json").read_text())["seeds"]
    rows = [row for seed in seeds for row in diagnostics(seed, args.archive)]
    write_rows(OUT / "goal_training_diagnostics.csv", rows)
    plot(rows, OUT / "goal_training_diagnostics.png")
    replay = list(supervisor_audit(seeds, args.archive))
    write_rows(OUT / "goal_supervisor_audit.csv", replay)
    summary = build_summary(rows, replay, seeds)
    (OUT / "goal_diagnostics_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Recovered {len(rows)} diagnostic observations and replayed {len(replay)} paired archived scenarios.")


if __name__ == "__main__":
    main()
