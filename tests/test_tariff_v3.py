from dataclasses import replace

import numpy as np
import pytest

from environment.scenarios_v2 import read_split_v2
from environment.tariff import BASE_FEATURES
from environment.tariff_v3 import PLANT_FEATURES, TariffEnvV3


@pytest.mark.parametrize("options", [{}, {"history_steps": 4}, {"identify": True}, {"forecast_steps": 0}])
def test_deployable_reset_does_not_reveal_true_plant(options):
    case = read_split_v2("validation_v2")[0]
    other = replace(case, plant=replace(case.plant, capacity=case.plant.capacity * 1.18, heat_w=4000.))
    env = TariffEnvV3(**options)
    observation, _ = env.reset(options={"scenario": case})
    changed, _ = env.reset(options={"scenario": other})
    np.testing.assert_array_equal(observation, changed)
    assert env.observation_space.contains(changed)
    assert len(changed) == len(env.feature_names)


def test_oracle_adds_only_explicit_plant_parameters():
    case = read_split_v2("validation_v2")[0]
    baseline = TariffEnvV3().reset(options={"scenario": case})[0]
    env = TariffEnvV3(oracle=True)
    augmented = env.reset(options={"scenario": case})[0]
    np.testing.assert_array_equal(augmented[:-len(PLANT_FEATURES)], baseline)
    expected = case.plant.capacity / env.nominal.capacity - 1
    assert augmented[-len(PLANT_FEATURES)] == pytest.approx(expected)


def test_history_uses_last_observed_temperature_and_nominal_command_power():
    case = read_split_v2("validation_v2")[0]
    env = TariffEnvV3(history_steps=4, identify=True)
    first, _ = env.reset(options={"scenario": case})
    index = env.feature_names.index("temperature_lag_1")
    assert first[index] == 0.
    second, _, _, _, info = env.step(np.array([.4], dtype=np.float32))
    assert second[index] == first[0]
    assert second[index + 1] == pytest.approx(info["applied"])
    assert second[index + 2] == pytest.approx(env.nominal.thermal_w(info["applied"]) / 20000.)
    np.testing.assert_array_equal(env.observe(), second)
    np.testing.assert_array_equal(env.reset(options={"scenario": case})[0], first)


def test_no_forecast_has_only_base_features():
    env = TariffEnvV3(forecast_steps=0)
    assert env.observation_space.shape == (BASE_FEATURES,)


def test_curriculum_keeps_validation_scenarios_unmodified():
    case = read_split_v2("validation_v2")[0]
    env = TariffEnvV3([case], curriculum=True, oracle=True)
    env.reset(seed=11)
    mid = env.nominal.capacity + .25 * (case.plant.capacity - env.nominal.capacity)
    assert env.plant.capacity == pytest.approx(mid)
    env.reset(options={"scenario": case})
    assert env.plant == case.plant
def test_feature_audit_checks_attainable_ranges_with_missing_measurements():
    from scripts.check_forecast_features_v3 import audit

    cases = read_split_v2("validation_v2")
    rows = list(audit(cases[:2], {"history_steps": 6, "identify": True}))
    assert any(row["feature"] == "effective_response" for row in rows)
    assert all(row["clipped_or_saturated_fraction"] <= .01 for row in rows)
