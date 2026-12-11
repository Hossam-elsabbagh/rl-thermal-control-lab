"""Aggregate raw v3 goal diagnostics into regular transition windows."""
from pathlib import Path
from statistics import mean
import json

import numpy as np

from scripts.goal_diagnostics_v3 import plot, write_rows


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/v3"
WINDOW = 25_000


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def summarize(run):
    info = json.loads(run.read_text(encoding="utf-8"))
    if info["steps"] != info["expected_steps"]:
        return
    raw = read(run.with_name("diagnostics.jsonl"))
    validation = read(run.with_name("validation.jsonl"))
    episodes = read(run.with_name("episodes.jsonl"))
    selected = int(info["best"].split("_")[1])
    for end in range(WINDOW, info["steps"] + 1, WINDOW):
        def in_window(r):
            return end - WINDOW < r["steps"] <= end
        rollouts = [row for row in raw if in_window(row)]
        samples = [row["r"] for row in episodes if in_window(row)]
        evaluations = [row for row in validation if in_window(row)]
        latest = evaluations[-1] if evaluations else None
        row = {"variant": info["variant"], "stage": run.parents[2].name, "seed": info["seed"],
               "steps": end, "selected_checkpoint": selected, "raw_episodes": len(samples),
               "validation_step": latest["steps"] if latest else None,
               "validation_success_rate": latest["validation_wins"] / latest["validation_scenarios"] if latest else None}
        for source, name in (("value_loss", "value_loss"), ("explained_variance", "explained_variance"),
                             ("entropy_loss", "entropy_loss"), ("std", "action_std"),
                             ("raw_reward_mean", "raw_reward_mean"), ("raw_reward_std", "raw_reward_std"),
                             ("reward_mean", "optimizer_reward_mean"), ("reward_std", "optimizer_reward_std")):
            values = [r[source] for r in rollouts if r.get(source) is not None]
            row[name] = mean(values) if values else None
        for q, tag in ((.1, "p10"), (.5, "median"), (.9, "p90")):
            row[f"episode_return_{tag}"] = float(np.quantile(samples, q)) if samples else None
        yield row


def main():
    records = sorted((OUT / "goal").glob("*/goal_*/seed_*/progress.json"))
    rows = [row for rec in records if rec.parents[2].name != "smoke" for row in summarize(rec)]
    write_rows(OUT / "goal_v3_training_windows.csv", rows)
    source = [row for row in rows if row["stage"] == "confirm_500000" and row["variant"] == "goal_normalized"]
    if source:
        plot(source, OUT / "goal_v3_confirmation_training.png")
    print(f"Recorded {len(rows)} training windows from completed CPU goal runs.")


if __name__ == "__main__":
    main()