"""Record a fresh, CPU-only reproduction on a team member's second computer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import venv

ROOT = Path(__file__).resolve().parents[1]


KEY_ARTIFACTS = ("requirements-lock.txt", "results/v4/split_manifest.json",
                 "results/v4/final/evaluation_lock.json", "config/search_v4.json",
                 "results/v4/final/paired_comparisons.csv")


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_command(command):
    start = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False,
                            encoding="utf-8", errors="replace")
    print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr, flush=True)
    return {"command": [str(item) for item in command], "exit_code": result.returncode,
            "seconds": time.perf_counter() - start, "output": result.stdout, "stderr": result.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", required=True, help="A short label for the separate team computer.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{2,30}", args.machine):
        parser.error("Use 2â€“30 letters, numbers, underscores or hyphens.")
    if sys.version_info[:2] != (3, 11):
        parser.error("Run this check with Python 3.11.")
    base = ROOT / f".venv-v4-independent-{args.machine}"
    output = ROOT / "results/v4" / f"independent_check_{args.machine}.json"
    if base.exists() or output.exists():
        parser.error("Choose a new machine/run label for a fresh environment and log.")
    venv.EnvBuilder(with_pip=True).create(base)
    python = base / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    commands = ([python, "-m", "pip", "install", "--requirement", ROOT / "requirements-lock.txt"],
                [python, "-m", "pytest", "-q"], [python, "-m", "scripts.v4_reproduce", "--smoke"])
    record = {"machine_label": args.machine, "system": platform.system(), "architecture": platform.machine(),
              "base_python": platform.python_version(), "commit": None, "commands": [], "hashes_sha256": {}}
    version = run_command(["git", "rev-parse", "HEAD"])
    if version["exit_code"] == 0:
        record["commit"] = version["output"].strip()
    for command in commands:
        outcome = run_command(command)
        record["commands"].append(outcome)
        if outcome["exit_code"] != 0:
            break
    record["hashes_sha256"] = {str(name): hash_file(ROOT / name) for name in KEY_ARTIFACTS if (ROOT / name).exists()}
    record["passed"] = len(record["commands"]) == len(commands) and all(
        row["exit_code"] == 0 for row in record["commands"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    print(f"Wrote {output.relative_to(ROOT)}", flush=True)
    raise SystemExit(0 if record["passed"] else 1)


if __name__ == "__main__":
    main()
