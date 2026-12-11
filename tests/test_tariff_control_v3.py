from dataclasses import replace

import numpy as np
import pytest

from environment.plant import HORIZON
from environment.scenarios import Scenario, default_plant
from environment.tariff import load_tariff
from environment.tariff_control_v3 import ControlledTariffEnv, nominal_projection


def scenario(temp=22.):
    p = default_plant()
    empty = [0.] * (HORIZON + 1)
    return Scenario(211, "nominal", p, temp, [temp] * (HORIZON + 1), empty, empty,
                    [False] * (HORIZON + 1))


def test_residual_zero_replays_nominal_feedforward_and_delta_is_bounded():
    env = ControlledTariffEnv(residual="feedforward_pid", residual_limit=.25)
    case = scenario(22.5)
    env.reset(options={"scenario": case})
    _, _, _, _, info = env.step(np.array([0.], dtype=np.float32))
    assert info["requested"] == pytest.approx(info["baseline_action"])
    _, _, _, _, info = env.step(np.array([1.], dtype=np.float32))
    assert info["requested"] >= info["baseline_action"]
    assert info["requested"] - info["baseline_action"] <= .250001


def test_nominal_projection_limits_unsafe_request_and_honors_ramp():
    plant = default_plant()
    tariff = replace(load_tariff(), ambient_noise_c=0., load_noise_w=0.)
    env = ControlledTariffEnv(tariff=tariff)
    obs, _ = env.reset(options={"scenario": scenario(23.99)})
    command = nominal_projection(plant, obs, tariff, 1.)
    assert -plant.ramp <= command < .65
    _, _, _, _, info = env.step(np.array([command], dtype=np.float32))
    assert info["temperature"] <= plant.upper


def test_comfort_weight_changes_only_the_reward_component():
    env = ControlledTariffEnv(comfort_weight=100.)
    env.reset(options={"scenario": scenario(24.1)})
    _, reward, _, _, info = env.step(np.array([0.], dtype=np.float32))
    assert info["outside_s"] > 0
    assert info["reward_comfort"] == pytest.approx(-100 * info["outside_s"] / 3600.)
    assert reward == pytest.approx(sum(value for key, value in info.items() if key.startswith("reward_")))