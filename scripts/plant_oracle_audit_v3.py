"""Compare the five full-budget plant-oracle policies with deployable validation references."""
from collections import defaultdict
import json
from statistics import mean

import torch

from controllers import PID
from controllers.tariff import TariffFeedback
from environment.scenarios import ROOT, default_plant
from environment.scenarios_v2 import read_split_v2
from scripts.evaluation import write_csv
from scripts.evidence_v3 import holm
from scripts.paired_statistics import paired_summary
from scripts.tariff_report_v3 import selected
from scripts.train import load_record
from scripts.train_tariff import TariffPolicy, run_path
from scripts.train_tariff_v3 import configuration, tariff_episode


def main():
    torch.set_num_threads(1)
    seeds = configuration()["seeds"]
    _, policies = selected(True, 500_000, ("randomized_oracle",), seeds)
    for seed in seeds:
        archive = run_path("ppo", seed, False, 24, "randomized")
        progress = load_record(archive)
        if not progress["complete"] or progress["steps"] != 500_000:
            raise ValueError("A full-budget archived randomized reference is missing.")
        policies["archived_randomized_ppo", seed] = (TariffPolicy.load(archive / progress["best"]), {"environment": {}})
    parameters = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    baseline = TariffFeedback(PID(**parameters["PID"]), default_plant().target)
    policies["PID", None] = (baseline, {"environment": {}})
    cases = read_split_v2("validation_v2")
    rows = []
    by_seed = defaultdict(list)
    for (name, seed), (policy, metadata) in policies.items():
        for case in cases:
            _, row = tariff_episode(policy, case, metadata["environment"])
            record = {"controller": name, "seed": seed, "scenario": case.identifier, "cost": row["cost"],
                      "minutes_outside": row["minutes_outside"], "successful": row["successful"]}
            rows.append(record)
            by_seed[name, seed].append(record)
    out = ROOT / "results/v3"
    write_csv(out / "oracle_validation_episodes.csv", rows)
    means = []
    for (name, seed), values in by_seed.items():
        means.append({"controller": name, "seed": seed, "scenarios": len(values),
                      **{field: mean(row[field] for row in values) for field in ("cost", "minutes_outside", "successful")}})
    write_csv(out / "oracle_validation_per_seed.csv", means)
    contrasts = []
    for label in ("PID", "archived_randomized_ppo"):
        source = {(row["scenario"], row["seed"]): row for row in rows if row["controller"] == label}
        oracle = [row for row in rows if row["controller"] == "randomized_oracle"]
        pairs = [(row["scenario"], row["seed"],
                  source[row["scenario"], row["seed"] if label != "PID" else None], row) for row in oracle]
        for metric in ("cost", "minutes_outside", "successful"):
            result = paired_summary(pairs, metric)
            differences = [-item for item in result["per_seed"].values()]
            contrasts.append({"baseline": label, "metric": metric, "oracle_minus_baseline": -result["difference"],
                              "ci95_low": -result["ci95"][1], "ci95_high": -result["ci95"][0],
                              "oracle_seed_delta_min": min(differences), "oracle_seed_delta_max": max(differences),
                              "p_raw": result["wilcoxon"]["p"], "scenarios": result["cases"]})
    for row, value in zip(contrasts, holm([row["p_raw"] for row in contrasts])):
        row["p_holm"] = value
    write_csv(out / "oracle_validation_comparisons.csv", contrasts)
    print(f"Recorded {len(rows)} oracle and reference validation episodes.")


if __name__ == "__main__":
    main()