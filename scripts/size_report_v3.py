"""Inventory the repository and propose archive candidates while retaining all files."""
import csv
import json
from pathlib import Path
import subprocess

from scripts.evaluation import write_csv


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/v3"


def tracked_paths():
    listing = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8")
    return {name for name in listing.split("\0") if name}


def report():
    tracked = tracked_paths()
    scopes = {"whole_worktree": tuple(tracked), "tracked_results": tuple(n for n in tracked if n.startswith("results/")),
              "tracked_models": tuple(n for n in tracked if n.startswith("models/")),
              "tracked_v3_results": tuple(n for n in tracked if n.startswith("results/v3/")),
              "tracked_v3_models": tuple(n for n in tracked if n.startswith("models/v3/"))}
    output = []
    for label, names in scopes.items():
        paths = [ROOT / name for name in names]
        output.append({"scope": label, "files": len(paths), "bytes": sum(path.stat().st_size for path in paths)})
    local = [path for sub in ("results/v3", "models/v3") for path in (ROOT / sub).rglob("*")
             if path.is_file() and path.relative_to(ROOT).as_posix() not in tracked
             and path.name not in ("size_report.csv", "deletion_candidates.csv")]
    output.append({"scope": "local_v3_artifacts", "files": len(local), "bytes": sum(path.stat().st_size for path in local)})
    git_directory = subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, text=True).strip()
    gitfiles = [file for file in (ROOT / git_directory).rglob("*") if file.is_file()]
    output.append({"scope": "git_including_history", "files": len(gitfiles),
                   "bytes": sum(path.stat().st_size for path in gitfiles)})
    return output, tracked


def proposals(tracked):
    archive_reader = ROOT / "results/v2/checkpoint_cleanup_candidates.csv"
    with archive_reader.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["path"]
            path = ROOT / name
            if path.exists():
                # The inherited manifest names checkpoint directories, not only files.
                files = [path] if path.is_file() else [f for f in path.rglob("*") if f.is_file()]
                yield {"path": name, "bytes": sum(f.stat().st_size for f in files),
                       "tracked": any(f.relative_to(ROOT).as_posix() in tracked for f in files),
                       "reason": "Inherited archival checkpoint. Its path is part of the frozen study.",
                       "action": "keep frozen"}
    recovery = json.loads((OUT / "training_interruptions.json").read_text(encoding="utf-8"))
    protected = {item["checkpoint"] for item in recovery["sac_resume_points"]}
    for run in sorted((ROOT / "models/v3/tariff").glob("candidate_*/frozen_sac_24/seed_*")):
        if not (run / "progress.json").is_file():
            continue
        info = json.loads((run / "progress.json").read_text(encoding="utf-8"))
        if info["steps"] != info["expected_steps"]:
            continue
        for path in sorted(run.glob("steps_*/resume_replay.pkl.gz")):
            name = path.relative_to(ROOT).as_posix()
            if (name in tracked or path.parent.name in (info["best"], info["latest"])
                    or path.parent.relative_to(ROOT).as_posix() in protected):
                continue
            yield {"path": name, "bytes": path.stat().st_size, "tracked": False,
                   "reason": "Intermediate SAC buffer. Removal would prevent resuming at this earlier step.",
                   "action": "keep pending approval"}
    for root in (ROOT / "results/v3", ROOT / "models/v3"):
        for path in sorted(root.glob("*/smoke/**/*")):
            if path.is_file():
                name = path.relative_to(ROOT).as_posix()
                yield {"path": name, "bytes": path.stat().st_size, "tracked": name in tracked,
                       "reason": "Regenerable smoke output. Retain until downstream checks are confirmed.",
                       "action": "keep pending approval"}


def main():
    rows, tracked = report()
    candidates = list(proposals(tracked))
    buffers = [r for r in candidates if r["path"].endswith("resume_replay.pkl.gz") and "/smoke/" not in r["path"]]
    rows.append({"scope": "review_local_intermediate_sac_buffers", "files": len(buffers),
                 "bytes": sum(r["bytes"] for r in buffers)})
    write_csv(OUT / "size_report.csv", rows)
    if candidates:
        write_csv(OUT / "deletion_candidates.csv", candidates)
    print(f"Recorded {len(rows)} size scopes and {len(candidates)} proposed candidates. No files were removed.")


if __name__ == "__main__":
    main()
