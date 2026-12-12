"""Check full training budgets against local progress and smoke records."""
import hashlib
import json
from pathlib import Path

from scripts.evaluation import write_csv
from scripts.reproduce_v3 import ALGORITHMS, CONTROL, CROSS_PLANT, GOAL, ROOT, STRESS


RESULTS = ROOT / "results/v3"
MODELS = ROOT / "models/v3"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_plan():
    goal = read(ROOT / "config/training_v3.json")["goal"]
    tariff = read(ROOT / "config/training_tariff_v3.json")
    winner = read(RESULTS / "goal_selection.json")["variant"]
    variants = dict.fromkeys(("randomized_oracle", *CROSS_PLANT, *CONTROL, *STRESS, *ALGORITHMS))
    for task, stage, cfg, names in (("goal", "candidate", goal, GOAL), ("goal", "confirm", goal, [winner]),
                                    ("tariff", "candidate", tariff, variants)):
        for name in names:
            for seed in cfg["seeds"]:
                yield task, stage, name, seed, cfg["full_steps"], cfg["smoke_steps"]


def inspect_run(task, stage, name, seed, budget, smoke_steps):
    tag = Path(task) / f"{stage}_{budget}" / name / f"seed_{seed}"
    smoke = read(RESULTS / task / "smoke" / name / f"seed_{seed}/progress.json")
    result = read(RESULTS / tag / "progress.json")
    model = read(MODELS / tag / "progress.json")
    if not smoke.get("checkpoint_reloaded"):
        raise ValueError(f"Missing smoke reload check for {tag}")
    for record, steps in ((smoke, smoke_steps), (result, budget), (model, budget)):
        if (record["steps"], record["expected_steps"], record["seed"], record["variant"]) != (steps, steps, seed, name):
            raise ValueError(f"Incomplete or mismatched training for {tag}")
    history = (RESULTS / tag / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    checkpoints = {entry["steps"] for entry in map(json.loads, history)}
    best = int(model["best"].split("_")[1])
    if model["best"] != result["best"] or best not in checkpoints or max(checkpoints) != budget:
        raise ValueError(f"Checkpoint selection disagrees with validation history for {tag}")
    path = MODELS / tag / model["best"] / "policy.zip"
    return {"task": task, "stage": stage, "variant": name, "seed": seed,
            "smoke_steps": smoke["steps"], "smoke_reloaded": smoke["checkpoint_reloaded"],
            "completed_steps": result["steps"], "seconds": result["seconds"],
            "validation_checkpoints": len(checkpoints), "selected_step": best,
            "selected_policy_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    rows = [inspect_run(*item) for item in training_plan()]
    write_csv(RESULTS / "training_audit.csv", rows)
    summary = {"command": "python -m scripts.training_audit_v3", "full_runs": len(rows),
               "full_transitions": sum(row["completed_steps"] for row in rows),
               "distinct_smoke_records": len({(r["task"], r["variant"], r["seed"]) for r in rows}),
               "summed_worker_seconds": sum(row["seconds"] for row in rows),
               "timing": "Concurrent training and validation time through saved checkpoints, excluding interrupted windows.",
               "scope": "One row per full run. Confirmation reuses the smoke check for its candidate and seed. "
                        "The 24-step PPO reference is shared across the control and algorithm comparisons."}
    text = json.dumps(summary, indent=2)
    (RESULTS / "training_audit.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
