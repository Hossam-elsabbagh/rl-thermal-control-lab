"""Summarize the independent v3 goal confirmation without reading a final holdout."""
from collections import defaultdict
from statistics import mean

from scripts.baseline_v3 import OUTPUT, read
from scripts.evidence_v3 import holm
from scripts.evaluation import write_csv
from scripts.paired_statistics import paired_summary


def main():
    validation = read("results/v3/goal_confirmation_validation.csv")
    test = read("results/v3/goal_archived_test_confirmation.csv")
    archive = read("results/v2/goal_challenge/episodes.csv")
    index = {(row["scenario"], row["supervised"]): row for row in archive
             if row["split"] == "test" and row["controller"] == "PID"}
    per_seed = defaultdict(list)
    for row in test:
        per_seed[row["seed"], row["supervised"]].append(row)
    means = []
    for (seed, supervised), rows in per_seed.items():
        win = [r for r in rows if r["goal_reached"] == "True"]
        means.append({"seed": int(seed), "supervised": supervised, "scenarios": len(rows),
                      "wins": len(win), "goal_success": len(win) / len(rows),
                      "catastrophes": sum(r["catastrophic"] == "True" for r in rows),
                      "kwh": mean(float(r["kwh"]) for r in rows),
                      "minutes_outside": mean(float(r["minutes_outside"]) for r in rows),
                      "winning_minutes_to_goal": mean(float(r["minutes_to_goal"]) for r in win) if win else None})
    write_csv(OUTPUT / "goal_archived_confirmation_per_seed.csv", means)
    comparisons = []
    for supervision in ("False", "True"):
        rows = [r for r in test if r["supervised"] == supervision]
        for metric in ("goal_success", "catastrophic", "kwh", "minutes_outside"):
            def value(row, key):
                if key == "goal_success":
                    return float(row.get("goal_reached", row.get("success")) == "True")
                if key == "catastrophic":
                    return float(row.get("catastrophic", "") == "True" or row.get("end_reason", "") == "catastrophic")
                return float(row[key])
            pairs = [(r["scenario"], r["seed"], {metric: value(index[r["scenario"], supervision], metric)},
                      {metric: value(r, metric)}) for r in rows]
            stats = paired_summary(pairs, metric)
            baseline = mean(r[2][metric] for r in pairs)
            candidate = mean(r[3][metric] for r in pairs)
            seed_means = [mean(p[3][metric] for p in pairs if p[1] == seed) for seed in sorted({p[1] for p in pairs})]
            comparisons.append({"supervised": supervision, "metric": metric, "ppo_mean": candidate,
                                "pid_mean": baseline, "ppo_minus_pid": -stats["difference"],
                                "ci95_low": -stats["ci95"][1], "ci95_high": -stats["ci95"][0],
                                "ppo_seed_min": min(seed_means), "ppo_seed_max": max(seed_means),
                                "scenarios": stats["cases"], "pairs": stats["pairs"],
                                "p_raw": stats["wilcoxon"]["p"]})
    for row, adjusted in zip(comparisons, holm([row["p_raw"] for row in comparisons])):
        row["p_holm"] = adjusted
    write_csv(OUTPUT / "goal_archived_confirmation_comparisons.csv", comparisons)
    passed = sum(float(r["validation_success"]) >= .9 for r in validation)
    print(f"{passed}/{len(validation)} confirmation seeds met the validation threshold.")


if __name__ == "__main__":
    main()