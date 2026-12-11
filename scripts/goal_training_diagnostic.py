"""Join goal validation metrics with measured PPO loss and exploration logs."""
import json

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from environment.scenarios import ROOT
from scripts.evaluation import write_csv

TAGS = ("train/value_loss", "train/entropy_loss", "train/std", "train/approx_kl")


def main():
    rows = []
    root = ROOT / "models/v2"
    for progress in sorted(root.glob("goal_reward_*/seed_*/progress.json")):
        data = json.loads(progress.read_text())
        if not data["complete"]:
            continue
        lines = [json.loads(line) for line in (progress.parent / "validation.jsonl").read_text().splitlines()]
        events = {tag: [] for tag in TAGS}
        for path in (progress.parent / "tensorboard").rglob("events.*"):
            log = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
            for tag in TAGS:
                if tag in log.Tags()["scalars"]:
                    events[tag].extend(log.Scalars(tag))
        for name in ("best", "latest"):
            target = int(data[name].removeprefix("steps_"))
            validation = next(value for value in lines if value["steps"] == target)
            evidence = {}
            for tag, points in events.items():
                previous = max((p for p in points if p.step <= target), key=lambda p: p.step, default=None)
                evidence[tag] = previous.value if previous else None
                evidence[f"{tag}_step"] = previous.step if previous else None
            rows.append({
                "variant": data["variant"], "seed": data["seed"], "recorded_budget": data["requested_steps"],
                "checkpoint_role": name, "steps": target, "goal_success_rate": validation["goal_success_rate"],
                "mae": validation["mae"], "outside_min": validation["minutes_outside"], **evidence,
            })
    if not rows:
        raise RuntimeError("No completed goal recording available.")
    write_csv(ROOT / "results/v2/goal_training_diagnostic.csv", rows)
    print(f"Saved {len(rows)} checkpoint diagnostics including the nearest available training-loss values.")


if __name__ == "__main__":
    main()
