"""Aggregate raw v3 goal diagnostics into regular transition windows."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean
import gzip
import json

import numpy as np

from scripts.goal_diagnostics_v3 import plot, write_rows


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/v3"
WINDOW = 25_000


def read(path):
    if path.exists():
        handle = path.open(encoding="utf-8")
    else:
        handle = gzip.open(path.with_suffix(path.suffix + ".gz"), "rt", encoding="utf-8")
    with handle:
        return [json.loads(line) for line in handle]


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


def archive_confirmation_logs(winner):
    selection = json.loads((OUT / "goal_selection.json").read_text(encoding="utf-8"))
    rows = []
    for seed in selection["seeds"]:
        folder = OUT / "goal" / f"confirm_{selection['candidate_budget']}" / winner / f"seed_{seed}"
        for name in ("diagnostics.jsonl", "episodes.jsonl"):
            source = folder / name
            compact = source.with_suffix(".jsonl.gz")
            if source.is_file():
                raw = source.read_bytes()
                if not compact.exists():
                    with compact.open("xb") as handle:
                        handle.write(gzip.compress(raw, compresslevel=6, mtime=0))
            else:
                raw = gzip.decompress(compact.read_bytes())
            packed = compact.read_bytes()
            if gzip.decompress(packed) != raw:
                raise ValueError(f"Compressed evidence differs from the source: {source}")
            rows.append({"seed": seed, "path": compact.relative_to(ROOT).as_posix(),
                         "raw_bytes": len(raw), "compressed_bytes": len(packed),
                         "raw_sha256": sha256(raw).hexdigest(), "compressed_sha256": sha256(packed).hexdigest()})
    write_rows(OUT / "goal_confirmation_log_manifest.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-confirmation-logs", action="store_true")
    args = parser.parse_args()
    winner = json.loads((OUT / "goal_selection.json").read_text(encoding="utf-8"))["variant"]
    if args.archive_confirmation_logs:
        archive_confirmation_logs(winner)
    records = sorted((OUT / "goal").glob("*/goal_*/seed_*/progress.json"))
    rows = [row for rec in records if rec.parents[2].name != "smoke" for row in summarize(rec)]
    write_rows(OUT / "goal_v3_training_windows.csv", rows)
    source = [row for row in rows if row["stage"] == "confirm_500000" and row["variant"] == winner]
    if source:
        plot(source, OUT / "goal_v3_confirmation_training.png")
    print(f"Recorded {len(rows)} training windows from completed CPU goal runs.")


if __name__ == "__main__":
    main()
