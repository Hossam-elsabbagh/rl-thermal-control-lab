"""Inventory the repository and propose archive candidates while retaining all files."""
import csv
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
            if path.is_file():
                yield {"path": name, "bytes": path.stat().st_size, "tracked": name in tracked,
                       "reason": "Inherited archival candidate. Confirm references and retention before removal.",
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
    write_csv(OUT / "size_report.csv", rows)
    candidates = list(proposals(tracked))
    if candidates:
        write_csv(OUT / "deletion_candidates.csv", candidates)
    print(f"Recorded {len(rows)} size scopes and {len(candidates)} proposed candidates. No files were removed.")


if __name__ == "__main__":
    main()