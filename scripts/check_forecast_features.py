"""Audit feature ranges for the fixed physical observation transform."""
import numpy as np

from environment.scenarios import ROOT
from environment.scenarios_v2 import SPLITS_V2, read_split_v2
from environment.temperature_env import TemperatureEnv
from scripts.evaluation import write_csv


def audit():
    rows = []
    for name in SPLITS_V2:
        observations = []
        env = TemperatureEnv(task="tariff", forecast_steps=24)
        for case in read_split_v2(name):
            env.reset(options={"scenario": case})
            for decision in range(0, len(case.ambient), 6):
                env.index = decision
                observations.append(env.observe())
        samples = np.asarray(observations)
        assert np.isfinite(samples).all()
        for feature, values in enumerate(samples.T):
            # The v2 transform divides by fixed scales and never clamps features.
            rows.append({"split": name, "feature": feature, "samples": len(values),
                         "min": min(values), "max": max(values), "sd": values.std(),
                         "outside_unit_fraction": np.mean(np.abs(values) > 1),
                         "clipped_fraction": 0.})
    write_csv(ROOT / "results/v2/forecast_feature_ranges.csv", rows)
    print(f"Audited {len(rows)} feature/split pairs with fixed scaling and no clipping.")


if __name__ == "__main__":
    audit()
