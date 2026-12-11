from dataclasses import replace
from math import exp

import numpy as np
import pytest

from environment.plant import Plant, kwh
from environment.scenarios import generate
from environment.temperature_env import RewardWeights, TemperatureEnv, reward_terms


def test_energy_and_reward_by_hand():
    plant = Plant(heat_w=3600, cool_w=7200, efficiency=.9, cop=3)
    assert plant.electrical_w(3600) == pytest.approx(4000)
    assert plant.electrical_w(-7200) == 2400
    assert plant.electrical_w(0) == 0
    assert kwh(3600, 300) == .3
    assert plant.maximum_energy == pytest.approx(1 / 3)
    args = (plant, RewardWeights(), 23, plant.maximum_energy / 2, .5, -.5)
    assert list(reward_terms(*args, True).values()) == pytest.approx([1, -1, -.25, -.1, 0])
    assert sum(reward_terms(*args, False).values()) == pytest.approx(-21.35)


def test_heat_balance_signs_equilibrium_and_units():
    plant = Plant(capacity=100_000, conductance=100)
    assert plant.advance(20, 30, 0, 0, 50) == 20.5
    assert plant.advance(20, 10, 0, 0, 50) == 19.5
    assert plant.advance(20, 20, 1200, 800, 50) == 21
    assert plant.advance(20, 20, -2000, 0, 50) == 19
    assert plant.advance(20, 10, 700, 300, 50) == 20
    assert replace(plant, capacity=200_000).advance(20, 30, 0, 0, 50) == 20.25
    assert replace(plant, conductance=200).advance(20, 30, 0, 0, 50) == 21


def test_euler_refinement_and_stability():
    plant = Plant()
    expected = 30 + (20 - 30) * exp(-plant.conductance * 1800 / plant.capacity)

    def error(dt):
        temp = 20
        for _ in range(1800 // dt):
            temp = plant.advance(temp, 30, 0, 0, dt)
            assert 20 <= temp <= 30
        return abs(temp - expected)

    assert error(25) < error(50) < error(300)
    with pytest.raises(ValueError, match="monotone"):
        Plant(capacity=100, substeps=1)


def test_temporary_unsafe_interval():
    class PulseEnv(TemperatureEnv):
        def forcings(self, index, substep):
            return 22, 40000 if substep == 0 else -40000

    plant = Plant(capacity=1e6, conductance=0, substeps=2)
    env = PulseEnv(supervise=False, weights=RewardWeights())
    env.reset(options={"scenario": generate(42, plant=plant, initial=22)})
    _, reward, terminated, truncated, row = env.step(np.array([0.]))
    assert row["temperature"] == 22
    assert row["outside_s"] == 150
    assert row["severity"] == 4
    assert reward == -20
    assert not terminated and not truncated


def test_actuator_and_cumulative_energy():
    plant = Plant(cool_w=0, ramp=.25)
    env = TemperatureEnv(supervise=False)
    env.reset(options={"scenario": generate(42, plant=plant, initial=22)})
    a = env.step([2.])[4]
    b = env.step([-1.])[4]
    assert a["requested"] == 2 and a["applied"] == .25
    assert b["applied"] == 0 and b["thermal_w"] == 0
    assert a["energy_kwh"] == pytest.approx(plant.maximum_energy / 4)
    assert b["cumulative_kwh"] == a["energy_kwh"]

