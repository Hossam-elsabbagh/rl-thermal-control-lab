"""Recompute the v3 starting point without modifying the archived releases."""
import csv
import json
import subprocess
from collections import Counter, defaultdict
from statistics import mean

from environment.scenarios import ROOT

OUTPUT = ROOT / "results" / "v3"
BASELINE_COMMIT = "1d572eda6f889b2c832263734e264badc80df74d"


def read(relative):
    with (ROOT / relative).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def episodes(relative, *, goal=False, legacy=False):
    groups = defaultdict(list)
    for row in read(relative):
        groups[(row.get("split", "test"), row["supervised"], row["controller"])].append(row)
    summaries = []
    for (split, safety, controller), rows in sorted(groups.items()):
        for seed in [None, *sorted({row["seed"] for row in rows if row.get("seed")})]:
            group = [row for row in rows if seed is None or row.get("seed") == seed]
            wins = [row for row in group if row["goal_reached" if legacy else "success" if goal else "successful"] == "True"]
            summary = dict(split=split, supervised=safety == "True", controller=controller,
                           seed=int(seed) if seed is not None else None,
                           scenarios=len({row["scenario"] for row in group}), episodes=len(group),
                           successes=len(wins), success_rate=len(wins) / len(group),
                           kwh=mean(float(row["kwh"]) for row in group),
                           minutes_outside=mean(float(row["minutes_outside"]) for row in group))
            if goal:
                summary.update(
                    minutes_to_goal=mean(float(row["minutes_to_goal"]) for row in wins) if wins else None,
                    end_reasons=dict(Counter(row["end_reason"] for row in group)),
                )
            else:
                summary["cost"] = mean(float(row["cost"]) for row in group)
            summaries.append(summary)
    return summaries


def sensitivity():
    past = read("results/accuracy/sensitivity_pairs.csv")
    modern = read("results/v2/sensitivity_randomized/episodes.csv")
    output = []
    for flag in ("False", "True"):
        archive = [row for row in past if row["supervised"] == flag]
        for name in sorted({row["controller"] for row in modern}):
            group = [row for row in modern if row["supervised"] == flag and row["controller"] == name]
            assert {row["case"] for row in archive} == {row["case"] for row in group}
            repeats = len(archive) // len(group)
            output.append(dict(supervised=flag == "True", controller=name, actual_runs=len(group),
                               pairs=len(archive), study_wins=repeats * sum(row["study_rule_success"] == "True" for row in group),
                               tariff_wins=repeats * sum(row["tariff_rule_success"] == "True" for row in group),
                               legacy_ppo_wins=sum(row["ppo_successful"] == "True" for row in archive),
                               legacy_pid_wins=sum(row["pid_successful"] == "True" for row in archive)))
    return output


def timings():
    runs = []
    for progress in sorted((ROOT / "models/v2").rglob("progress.json")):
        record = json.loads(progress.read_text(encoding="utf-8"))
        runs.append({"path": progress.relative_to(ROOT).as_posix(), "seed": record["seed"],
                     "steps": record["steps"], "seconds": record["seconds"],
                     "complete": record["complete"]})
    return runs


def disk_usage():
    # Scope is the Git tree plus the Git object database, not local venvs and caches.
    tree = subprocess.check_output(["git", "ls-tree", "-rlz", BASELINE_COMMIT], cwd=ROOT)
    blobs = {}
    for entry in tree.split(b"\0"):
        if entry:
            metadata, name = entry.split(b"\t", 1)
            blobs[name] = int(metadata.split()[-1])
    git_dir = ROOT / subprocess.check_output(["git", "rev-parse", "--git-common-dir"],
                                              cwd=ROOT, text=True).strip()
    return {"tracked_worktree_bytes": sum(blobs.values()),
            "git_directory_bytes": sum(path.stat().st_size for path in git_dir.rglob("*") if path.is_file()),
            "tracked_results_bytes": sum(size for name, size in blobs.items() if name.startswith(b"results/")),
            "source_commit": BASELINE_COMMIT, "scope": "Git blob bytes in the original tree; Git directory on this machine"}


def snapshot():
    goal = episodes("results/v2/goal_challenge/episodes.csv", goal=True)
    frozen = episodes("results/v2/tariff_frozen_24_ppo/episodes.csv")
    randomized = episodes("results/v2/tariff_randomized_24_ppo/episodes.csv")
    nominal = {r["controller"]: r for r in frozen if r["split"] == "test" and not r["supervised"] and r["seed"] is None}
    diagnostics = read("results/v2/goal_training_diagnostic.csv")
    smoke = []
    for variant, model in (("tariff_smoke_frozen_24_ppo_sac", "SAC"), ("tariff_smoke_frozen_12_ppo", "PPO")):
        root = f"results/v2/{variant}"
        paired = json.loads((ROOT / root / "paired_summary.json").read_text(encoding="utf-8"))
        smoke.append({"variant": variant, "candidate": model,
                      "test_cases": len({r["scenario"] for r in read(root + "/episodes.csv") if r["split"] == "test"}),
                      "raw_p_values": sorted({r["summary"]["wilcoxon"]["p"] for r in paired["comparisons"]
                                              if r["candidate"] == model and r["summary"]})})
    candidates = read("results/v2/checkpoint_cleanup_candidates.csv")
    mentor = (ROOT / "docs/Mentor_Review.md").read_text(encoding="utf-8")
    return {
        "sources": {
            "goal": "results/v2/goal_challenge/episodes.csv",
            "legacy_goal": "results/goal_challenge/episodes.csv",
            "goal_training": "results/v2/goal_training_diagnostic.csv",
            "frozen_tariff": "results/v2/tariff_frozen_24_ppo/episodes.csv",
            "randomized_tariff": "results/v2/tariff_randomized_24_ppo/episodes.csv",
            "sensitivity": ["results/accuracy/sensitivity_pairs.csv", "results/v2/sensitivity_randomized/episodes.csv"],
        },
        "goal": goal, "legacy_goal": episodes("results/goal_challenge/episodes.csv", goal=True, legacy=True),
        "goal_training": diagnostics, "frozen_tariff": frozen, "randomized_tariff": randomized,
        "nominal_cost_delta_percent": {name: 100 * (nominal["PPO"]["cost"] / nominal[name]["cost"] - 1)
                                       for name in nominal if name != "PPO"},
        "sensitivity": sensitivity(), "smoke": smoke, "timings": timings(), "size": disk_usage(),
        "cleanup_candidate_count": len(candidates),
        "cleanup_candidates_still_present": sum((ROOT / row["path"]).exists() for row in candidates),
        "mentor_pending_rows": sum(line.rstrip().endswith("Pending |") for line in mentor.splitlines()),
        "manual_verification": {"independent_machine": "pending", "live_colab": "pending"},
    }


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "baseline_snapshot.json").write_text(json.dumps(snapshot(), indent=2) + "\n", encoding="utf-8")
