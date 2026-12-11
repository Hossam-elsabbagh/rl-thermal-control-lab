"""Measure failure modes of the archived tariff models by stress type."""
from collections import defaultdict
from statistics import mean

from environment.scenarios import ROOT, read_split
from environment.scenarios_v2 import read_split_v2
from scripts.baseline_v3 import read
from scripts.evaluation import unattainable_minutes, write_csv


def summarize(study, split, reader):
    scenarios = {case.identifier: case for case in reader(split)}
    feasibility = {identifier: unattainable_minutes(case) for identifier, case in scenarios.items()}
    groups = defaultdict(list)
    episodes = read(f"results/v2/{study}/episodes.csv")
    for row in episodes:
        if row["split"] == split:
            key = (row["supervised"] == "True", row["controller"], scenarios[row["scenario"]].kind)
            groups[key].append(row)
    for (supervised, controller, stress), rows in sorted(groups.items()):
        failures = [row for row in rows if row["successful"] != "True"]
        catastrophic = [row for row in failures if row["catastrophic"] == "True"]
        comfort_failure = [row for row in failures if float(row["minutes_outside"]) > 14.4]
        subset = sorted({row["scenario"] for row in rows})
        yield {"archive": study, "split": split, "supervised": supervised, "controller": controller,
               "stress_type": stress, "episodes": len(rows), "scenarios": len(subset),
               "successes": len(rows) - len(failures), "failures": len(failures),
               "catastrophic_failures": len(catastrophic), "comfort_failures": len(comfort_failure),
               "other_failure": sum(row["catastrophic"] != "True" and float(row["minutes_outside"]) <= 14.4
                                    for row in failures),
               "minutes_outside": mean(float(row["minutes_outside"]) for row in rows),
               "mean_worst_deviation_c": mean(float(row["max_deviation"]) for row in rows),
               "mean_cost": mean(float(row["cost"]) for row in rows),
               "unattainable_minutes_scenario_mean": mean(feasibility[ident] for ident in subset)}


def main():
    rows = list(summarize("tariff_frozen_24_ppo", "robustness", read_split))
    rows.extend(summarize("tariff_randomized_24_ppo", "test_ood", read_split_v2))
    write_csv(ROOT / "results/v3/stress_failure_breakdown.csv", rows)
    print(f"Wrote {len(rows)} archived stress/controller/supervision summaries.")


if __name__ == "__main__":
    main()