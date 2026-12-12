"""Cross-check the published episode grid and statistics without running a controller."""
import argparse
from collections import Counter
import json
from math import isclose
import sqlite3

from scripts.final_evaluation_v3 import (
    OUT, ROOT, SOURCE, final_comparisons, json_file, per_seed, target_outcomes, verify_published,
)
from scripts.render_final_docs_v3 import read_csv


def expected_grid(lock):
    conventional = {"PID", "Thermostat"}
    tariff_only = {"Nominal MPC", "Adaptive MPC", "Oracle MPC", "Feed-forward PID"}
    for group in lock["groups"].values():
        task = group["task"]
        controllers = {(p["variant"], p["seed"])
                       for p in [*group["policies"], *group.get("reference_policies", ())]}
        controllers.update((name, None) for name in conventional)
        if task == "tariff":
            controllers.update((name, None) for name in tariff_only)
        for split in group["splits"]:
            cases = json_file(ROOT / lock["scenarios"][split]["path"])
            for case in cases:
                for name, seed in controllers:
                    yield task, split, case["identifier"], name, seed


def parse_episode(row):
    episode = dict(row, seed=int(row["seed"]) if row["seed"] else None)
    for key in ("successful", "completed", "catastrophic", "goal_reached", "tariff_rule_success", "study_rule_success"):
        if key in row:
            if row[key] not in ("True", "False"):
                raise ValueError(f"Invalid flag for {key}")
            episode[key] = row[key] == "True"
    for key in ("mae", "minutes_outside", "kwh", "cost"):
        if key in row:
            episode[key] = float(row[key])
    if episode["catastrophic"] != (row["termination"] == "catastrophic"):
        raise ValueError("Termination mismatch")
    if row["task"] == "goal":
        success = episode["goal_reached"]
    else:
        success = episode["completed"] and episode["minutes_outside"] <= 14.4
        if episode["tariff_rule_success"] != success or episode["study_rule_success"] != (success and episode["mae"] <= .8):
            raise ValueError("Comfort rule mismatch")
    if success != episode["successful"]:
        raise ValueError("Success flag mismatch")
    return episode


def check_grid(expected, actual):
    expected, actual = Counter(expected), Counter(actual)
    if expected != actual or set(actual.values()) != {1}:
        raise ValueError("Missing, duplicate or unexpected scenario / policy / seed")


def compare_table(rows, filename):
    saved = read_csv(OUT / filename)
    for expected, row in zip(rows, saved, strict=True):
        for field, value in expected.items():
            text = row[field]
            if isinstance(value, (float, int)):
                if isclose(float(text), value, abs_tol=1e-11, rel_tol=1e-10):
                    continue
            elif text == ("" if value is None else value):
                continue
            raise ValueError(f"{filename} mismatch in {field}")
    return len(saved)


def audit(*, ledger=False):
    verify_published()
    lock = json_file(OUT / "evaluation_lock.json")
    results = {name: [parse_episode(r) for r in read_csv(OUT / f"{name}_episodes.csv")]
               for name in ("goal", "tariff")}
    rows = results["goal"] + results["tariff"]
    measured = [(r["task"], r["split"], r["scenario"], r["controller"], r["seed"]) for r in rows]
    check_grid(expected_grid(lock), measured)
    if ledger:
        db = sqlite3.connect((OUT / "evaluation_ledger.sqlite").as_uri() + "?mode=ro", uri=True)
        try:
            recorded = db.execute("SELECT identifier, status FROM runs").fetchall()
            check_grid((("/".join(map(str, key)), "done") for key in measured), recorded)
        finally:
            db.close()
    if target_outcomes(results, lock) != json_file(OUT / "target_status.json"):
        raise ValueError("Target decisions differ from the episode evidence")
    return {"command": "python -m scripts.audit_release_v3" + (" --ledger" if ledger else ""),
            "local_ledger_checked": ledger, "unique_episodes": len(measured),
            "episodes_by_task": {name: len(items) for name, items in results.items()},
            "per_seed_rows": compare_table(per_seed(rows), "per_seed.csv"),
            "paired_tests": compare_table(final_comparisons(rows), "paired_comparisons.csv"),
            "checks": ["release digests", "locked checkpoints", "complete scenario grid", "success rules",
                       "seed means", "paired intervals and Holm correction", "target outcomes"], "passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", action="store_true", help="Also verify the local execution ledger and save the audit.")
    args = parser.parse_args()
    report = json.dumps(audit(ledger=args.ledger), indent=2)
    if args.ledger:
        (SOURCE / "release_audit.json").write_text(report + "\n", encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
