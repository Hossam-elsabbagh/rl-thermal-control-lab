"""Verify resuming SAC from the midpoint of a completed v3 smoke run."""
import json
from pathlib import Path
import shutil
import tempfile

from scripts import train_tariff_v3 as training
from scripts.train import save_json


ROOT = Path(__file__).resolve().parents[1]


def main():
    variant = "frozen_sac_24"
    seed = 11
    budget = training.configuration()["smoke_steps"]
    start = budget // 2
    label = f"steps_{start:07d}"
    run = Path("smoke") / variant / f"seed_{seed}"
    logs = training.RESULTS / run
    source = training.MODELS / run / label
    records = [json.loads(line) for line in (logs / "validation.jsonl").read_text().splitlines()]
    previous = next(item for item in records if item["steps"] == start)
    failed = source / "resume_replay.tmp"
    old_state = {"observed": failed.exists(), "bytes": failed.stat().st_size if failed.exists() else None,
                 "relative_artifact": failed.relative_to(ROOT).as_posix(),
                 "cause": "SB3 open_path rejected gzip.GzipFile as a replay-buffer stream"}
    model_base = ROOT / "models/v3"
    result_base = ROOT / "results/v3"
    training.MODELS = Path(tempfile.mkdtemp(prefix="sac_resume_", dir=model_base))
    training.RESULTS = Path(tempfile.mkdtemp(prefix="sac_resume_", dir=result_base))
    clone = training.MODELS / run
    clone.mkdir(parents=True)
    shutil.copytree(source, clone / label)
    save_json(clone / "progress.json", previous)
    training.run(variant, seed, budget, True, True)
    resumed = json.loads((training.RESULTS / run / "progress.json").read_text())
    tail_seconds = resumed["seconds"] - previous["seconds"]
    audit = {"resumed_segment_seconds": tail_seconds, "variant": variant, "seed": seed, "restored_transitions": start,
             "completed_transitions": resumed["steps"], "checkpoint_reloaded": resumed["checkpoint_reloaded"],
             "seconds_including_first_segment": resumed["seconds"],
             "failed_initial_checkpoint": old_state}
    if resumed["steps"] != budget or not resumed["checkpoint_reloaded"]:
        raise ValueError("SAC resume check did not reach and reload the configured smoke budget.")
    save_json(result_base / "sac_resume_verification.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()