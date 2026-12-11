from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env as gym_checker
from stable_baselines3.common.env_checker import check_env as sb3_checker

from controllers import PID, Thermostat
from environment.plant import Plant
from environment.scenarios import SPLITS, generate, read_split
from environment.temperature_env import TemperatureEnv
from scripts.evaluation import savings, simulate, unattainable_minutes
from scripts.experiments import METRICS, aggregates


def test_official_checkers():
    gym_checker(TemperatureEnv(), skip_render_check=True)
    sb3_checker(TemperatureEnv())


def test_reset_step_and_replay():
    env = TemperatureEnv()
    assert env.action_space.shape == (1,)
    obs, info = env.reset(seed=7)
    assert obs.dtype == np.float32 and obs.shape == (18,)
    assert np.isfinite(obs).all() and env.observation_space.contains(obs)
    expected = [env.step([.2]) for _ in range(20)]
    actual, other_info = env.reset(seed=7)
    np.testing.assert_array_equal(obs, actual)
    assert info == other_info
    for first in expected:
        second = env.step([.2])
        np.testing.assert_array_equal(first[0], second[0])
        assert first[1:] == second[1:]
    with pytest.raises(ValueError):
        env.step([float("nan")])


def test_horizon_and_ordinary_violation():
    s = generate(20, plant=Plant(conductance=0), initial=19, extra_load=-100)
    s = replace(s, load=[0.] * 289)
    env = TemperatureEnv(supervise=False)
    env.reset(options={"scenario": s})
    for i in range(288):
        _, _, terminated, truncated, row = env.step([0.])
        assert not terminated
        assert truncated == (i == 287)
        assert row["violation"]
    assert row["seconds"] == 86400
    with pytest.raises(RuntimeError):
        env.step([0.])


def test_catastrophic_integration_stops_early():
    s = replace(generate(25, initial=37.9), load=[30000.] * 289)
    env = TemperatureEnv(supervise=False)
    env.reset(options={"scenario": s})
    _, _, terminated, truncated, row = env.step([0.])
    assert terminated and not truncated and row["end_reason"] == "catastrophic"
    assert 0 < row["seconds"] < 300


@pytest.mark.parametrize("missing,noise", [(True, 0.), (False, float("inf")), (False, float("nan"))])
def test_bad_sensor_fallback_and_ramp(missing, noise):
    s = generate(25, plant=Plant(ramp=.15))
    s.noise[1] = noise
    s.missing[1] = missing
    env = TemperatureEnv()
    env.reset(options={"scenario": s})
    env.step([1.])
    obs, _, _, _, row = env.step([.9])
    assert row["safety_override"] and row["override_reason"] == "invalid_sensor"
    assert row["requested"] == .9 and row["applied"] == 0.
    assert np.isfinite(obs).all()


def test_band_fallback():
    s = generate(25, initial=19)
    env = TemperatureEnv()
    env.reset(options={"scenario": s})
    row = env.step([-1.])[4]
    assert row["override_reason"] == "measured_band_breach"
    assert row["applied"] == s.plant.ramp


def sample(error, previous=0):
    obs = np.zeros(17)
    obs[4], obs[0], obs[3], obs[10] = 22, 22 - error, previous, 1
    return obs


def test_thermostat_and_pid():
    t = Thermostat()
    assert t(sample(1)) == 1
    assert t(sample(.5)) == 1
    assert t(sample(.1)) == 0
    assert t(sample(-1)) == -1
    t.reset()
    assert t(sample(-.5)) == 0
    pid = PID()
    assert pid(sample(20)) == 1
    for _ in range(10):
        assert pid(sample(20, previous=1)) == 1
        assert pid.integral == 0
    pid(sample(19, previous=1))
    assert -12 < pid.derivative < 0
    pid.reset()
    assert pid.derivative == 0 and pid.previous is None
    assert pid(sample(-20)) == -1


def test_splits_and_paired_metrics():
    seed_sets = [{s.seed for s in read_split(split)} for split in SPLITS]
    assert len(set.union(*seed_sets)) == sum(map(len, seed_sets))
    s = read_split("test")[0]
    left, baseline = simulate(Thermostat(), s)
    right, result = simulate(PID(), s)
    assert [r["ambient"] for r in left] == [r["ambient"] for r in right]
    assert result["minutes_safe"] + result["minutes_outside"] == 1440
    assert result["kwh"] == pytest.approx(sum(r["energy_kwh"] for r in right))
    assert result["mae"] == pytest.approx(sum(abs(r["temperature"] - 22) for r in right) / 288)
    assert savings(baseline, result | {"completed": False, "successful": False, "kwh": .01}) is None
    assert unattainable_minutes(generate(40029, "infeasible_load")) > 0


def test_savings_eligibility():
    base = dict(successful=True, minutes_outside=0, max_deviation=0, mae=.25, kwh=10)
    assert savings(base, base | {"kwh": 9}) == 10
    assert savings(base, base | {"minutes_outside": 1}) is None
    assert savings(base, base | {"mae": .5}) is None
    assert savings(base | {"kwh": 0}, base) is None


def test_scenario_and_seed_variability_are_distinct(tmp_path):
    rows = []
    for case, seed, energy in [("A", 11, 1), ("A", 29, 3), ("B", 11, 7), ("B", 29, 9)]:
        row = {metric: energy for metric in METRICS}
        rows.append(row | dict(controller="PPO", scenario=case, seed=seed, kind="nominal", supervised=False))
    aggregates(pd.DataFrame(rows), tmp_path)
    scenarios = pd.read_csv(tmp_path / "scenario_means.csv")
    seeds = pd.read_csv(tmp_path / "seed_means.csv")
    assert list(scenarios.kwh) == [2, 8]
    assert list(seeds.kwh) == [4, 6]


def test_saved_test_trace_matches_generator():
    stored = read_split("test")[0]
    replay = generate(stored.seed)
    # Vectorized cosine can differ by a few ULPs between Windows and Linux.
    np.testing.assert_allclose(stored.ambient, replay.ambient, rtol=0, atol=1e-12)
    assert replace(stored, ambient=replay.ambient) == replay

