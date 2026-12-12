"""Audit ranges of all tariff feature schemas without using final holdouts."""
import argparse

import numpy as np

from controllers import PID
from controllers.tariff import TariffFeedback
from environment.scenarios import ROOT, default_plant
from environment.scenarios_v2 import read_split_v2
from environment.plant import HORIZON
from environment.tariff import FORECAST_WIDTH, LOAD_SCALE
from environment.tariff_v3 import PLANT_FEATURES, TariffEnvV3
from scripts.evaluation import write_csv
from scripts.train_tariff_v3 import configuration


def reference_observation(env, history):
    """Reconstruct the scaled inputs before any observation-space clipping."""
    angle = 2 * np.pi * env.index / HORIZON
    temperature = (env.last_good - 22.) / 10.
    features = [temperature, env.applied, env.sensor_valid, np.sin(angle), np.cos(angle),
                env.tariff.price(env.index) / env.tariff.price_scale]
    features.extend(env.forecasts[env.index, :env.visible_forecast * FORECAST_WIDTH])
    if env.history_steps:
        for lag in range(1, env.history_steps + 1):
            if lag > len(history):
                features.extend((0., 0., 0., 0.))
                continue
            observed, valid, action = history[-lag]
            features.extend((observed, action, env.nominal.thermal_w(action) / LOAD_SCALE, valid))
        valid_pair = history and history[-1][1] and env.sensor_valid
        features.append((temperature - history[-1][0]) * 10. if valid_pair else 0.)
    if env.oracle:
        features.extend(getattr(env.plant, field) / getattr(env.nominal, field) - 1. for field in PLANT_FEATURES)
    if env.estimator is not None:
        estimator = env.estimator
        features.extend(estimator.beta / estimator.reference - 1.)
        features.append(np.log1p(estimator.updates) / np.log1p(HORIZON))
    return features


def audit(cases, options):
    env = TariffEnvV3(**options)
    controller = TariffFeedback(PID(kp=.55, ki=.5, kd=0.), default_plant().target)
    by_episode, raw = [], []
    for case in cases:
        controller.reset()
        obs, _ = env.reset(options={"scenario": case})
        episode = [obs]
        history = []
        raw.append(reference_observation(env, history))
        for _ in range(len(case.noise) - 1):
            before, valid = (env.last_good - 22.) / 10., env.sensor_valid
            obs, _, terminated, truncated, _ = env.step(np.array([controller(obs)], dtype=np.float32))
            history.append((before, valid, env.applied))
            raw.append(reference_observation(env, history))
            episode.append(obs)
            if terminated or truncated:
                break
        by_episode.append(np.asarray(episode))
    samples = np.concatenate(by_episode)
    physical = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(samples).all() or not np.isfinite(physical).all():
        raise ValueError("Non-finite tariff observations.")
    changed = ~np.isclose(samples, physical, rtol=1e-5, atol=2e-6)
    for index, name in enumerate(env.feature_names):
        array = samples[:, index]
        low, high = env.observation_space.low[index], env.observation_space.high[index]
        saturated = np.mean((array <= low) | (array >= high) | changed[:, index])
        if saturated > .01:
            raise ValueError(f"{name} has {saturated:.2%} bounded or distorted samples.")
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
