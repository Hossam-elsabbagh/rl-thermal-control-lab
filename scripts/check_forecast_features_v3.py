"""Audit ranges of all tariff feature schemas without using final holdouts."""
import argparse

import numpy as np

from controllers import PID
from controllers.tariff import TariffFeedback
from environment.scenarios import ROOT, default_plant
from environment.scenarios_v2 import read_split_v2
from environment.tariff_v3 import TariffEnvV3
from scripts.evaluation import write_csv
from scripts.train_tariff_v3 import configuration


def audit(cases, options):
    env = TariffEnvV3(**options)
    controller = TariffFeedback(PID(kp=.55, ki=.5, kd=0.), default_plant().target)
    by_episode = []
    for case in cases:
        controller.reset()
        obs, _ = env.reset(options={"scenario": case})
        episode = [obs]
        for _ in range(len(case.noise) - 1):
            obs, _, terminated, truncated, _ = env.step(np.array([controller(obs)], dtype=np.float32))
            episode.append(obs)
            if terminated or truncated:
                break
        by_episode.append(np.asarray(episode))
    samples = np.concatenate(by_episode)
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite tariff observations.")
    for index, name in enumerate(env.feature_names):
        array = samples[:, index]
        low, high = env.observation_space.low[index], env.observation_space.high[index]
        saturated = np.mean((array <= low) | (array >= high))
        if saturated > .01:
            raise ValueError(f"{name} has {saturated:.2%} of samples at or beyond its physical transform bounds.")
        yield {"feature": name, "samples": len(array), "minimum": float(array.min()),
               "maximum": float(array.max()), "clipped_or_saturated_fraction": float(saturated)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    config = configuration()
    rows = []
    splits = ("validation_v2",) if args.validation_only else ("train_v2", "validation_v2")
    for split in splits:
        cases = read_split_v2(split)
        cached = {}
        for variant, setting in config["variants"].items():
            options = setting.get("environment", {})
            # Control variants are verified by the control tests. This audit covers the
            # randomized observation ablations and their forecast-only references.
            if not options.keys() <= {"forecast_steps", "history_steps", "oracle", "identify", "curriculum"}:
                continue
            key = tuple(sorted(options.items()))
            if key not in cached:
                cached[key] = list(audit(cases, options))
            rows.extend({"split": split, "variant": variant, **stats} for stats in cached[key])
    path = ROOT / "results/v3/forecast_feature_ranges.csv"
    write_csv(path, rows)
    print(f"Audited {len(rows)} feature/variant/split combinations.")


if __name__ == "__main__":
    main()