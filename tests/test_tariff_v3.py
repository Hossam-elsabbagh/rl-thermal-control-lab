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


def test_feature_audit_detects_internal_clipping_inside_gym_bounds(monkeypatch):
    from scripts.check_forecast_features_v3 import audit

    original = TariffEnvV3.observe

    def clipped_observation(env):
        values = original(env)
        values[5] = min(.4, values[5])
        return values

    monkeypatch.setattr(TariffEnvV3, "observe", clipped_observation)
    with pytest.raises(ValueError, match="price"):
        list(audit(read_split_v2("validation_v2")[:1], {}))


def test_online_identification_recovers_effective_coefficients_under_excitation():
    from environment.scenarios import default_plant
    from environment.tariff import AMBIENT_SCALE, LOAD_SCALE
    from environment.tariff_v3 import OnlineIdentification

    model = default_plant()
    estimator = OnlineIdentification(model)
    target = estimator.reference * np.array([1.3, .7])
    for k in range(160):
        command = .8 * np.sin(k / 3)
        ambient = 22. + 11. * np.cos(k / 5)
        load = 450.
        vector = np.array([(model.thermal_w(command) + load) / LOAD_SCALE, (ambient - 22.) / AMBIENT_SCALE])
        estimator.update(float(vector @ target), command, ambient, load, 22.)
    assert estimator.beta == pytest.approx(target, rel=.025)
    assert estimator.updates >= 150
    assert np.linalg.eigvalsh(estimator.covariance).min() > 0.


def test_sac_replay_checkpoint_round_trip(tmp_path):
    from stable_baselines3 import SAC

    from scripts.train_tariff_v3 import restore_replay, save_replay

    env = TariffEnvV3()
    obs, _ = env.reset(seed=11)
    policy = SAC("MlpPolicy", env, buffer_size=8, seed=11, device="cpu")
    buffer = policy.replay_buffer
    action = np.array([[.23]], dtype=np.float32)
    buffer.add(obs[None], obs[None], action, np.array([3.]), np.array([False]), [{}])
    save_replay(policy, tmp_path)
    buffer.reset()
    restore_replay(policy, tmp_path)
    assert policy.replay_buffer.pos == 1
    assert policy.replay_buffer.rewards[0, 0] == 3.
    np.testing.assert_array_equal(policy.replay_buffer.actions[0], action)
