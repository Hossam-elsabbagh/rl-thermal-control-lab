"""Generate comparable v2 reference intervals for the v3 project targets."""
import csv
from statistics import mean

from scripts.baseline_v3 import OUTPUT, read
from scripts.evidence_v3 import holm
from scripts.paired_statistics import paired_summary


COMPARISONS = (
    ("T1", "goal_challenge", "test", "PID", "success"),
    ("T2", "tariff_randomized_24_ppo", "test_v2", "PID", "cost"),
    ("T2", "tariff_randomized_24_ppo", "test_v2", "PID", "minutes_outside"),
    ("T2", "tariff_randomized_24_ppo", "test_ood", "PID", "cost"),
    ("T2", "tariff_randomized_24_ppo", "test_ood", "PID", "minutes_outside"),
    ("T3", "tariff_frozen_24_ppo", "test", "PID", "cost"),
    ("T3", "tariff_frozen_24_ppo", "test", "MPC (known plant)", "cost"),
    ("T4", "tariff_frozen_24_ppo", "robustness", "PID", "successful"),
    ("T4", "tariff_frozen_24_ppo", "robustness", "PID", "cost"),
)


def number(value):
    if value in ("True", "False"):
        return float(value == "True")
    return float(value)


def baseline_comparisons():
    rows = []
    for target, study, split, baseline, field in COMPARISONS:
        data = [e for e in read(f"results/v2/{study}/episodes.csv")
                if e["split"] == split and e["supervised"] == "False"]
        reference = {e["scenario"]: number(e[field]) for e in data if e["controller"] == baseline}
        candidates = [e for e in data if e["controller"] == "PPO"]
        pairs = [(e["scenario"], e["seed"], {"metric": reference[e["scenario"]]}, {"metric": number(e[field])})
                 for e in candidates]
        report = paired_summary(pairs, "metric")
        base = mean(b["metric"] for _, _, b, _ in pairs)
        candidate = mean(c["metric"] for _, _, _, c in pairs)
        rates_by_seed = [
            mean(c["metric"] for _, key, _, c in pairs if key == seed)
            for seed in sorted({pair[1] for pair in pairs})
        ]
        rows.append({"target": target, "archive": study, "split": split, "baseline": baseline,
                     "metric": field, "baseline_mean": base, "ppo_mean": candidate,
                     "ppo_minus_baseline": -report["difference"],
                     "ci95_lower": -report["ci95"][1], "ci95_upper": -report["ci95"][0],
                     "percent_change": 100 * (candidate / base - 1.) if base else None,
                     "ppo_seed_min": min(rates_by_seed), "ppo_seed_max": max(rates_by_seed),
                     "scenarios": report["cases"], "pairs": report["pairs"],
                     "p_raw": report["wilcoxon"]["p"], "effect_dz": -report["effect_dz"] if report["effect_dz"] is not None else None})
    for row, adjusted in zip(rows, holm([row["p_raw"] for row in rows])):
        yield row | {"p_holm": adjusted}


def main():
    rows = list(baseline_comparisons())
    with (OUTPUT / "target_baseline_intervals.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Recomputed {len(rows)} paired reference contrasts from the archived episode CSVs.")


if __name__ == "__main__":
    main()