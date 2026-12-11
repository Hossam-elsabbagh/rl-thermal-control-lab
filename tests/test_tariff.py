from dataclasses import replace

import numpy as np
import pytest

from controllers.tariff import ThermalMPC
from environment.plant import Plant
from environment.scenarios import generate
from environment.tariff import decode_forecast, load_tariff
from environment.temperature_env import TemperatureEnv
from scripts.paired_statistics import paired_summary, signed_rank


def test_tariff_energy_cost_without_setpoint_shaping():
    plant = Plant(conductance=0.)
    case = generate(3, plant=plant, initial=23., noise_sd=0.)
    case = replace(case, load=[0.] * len(case.load))
    env = TemperatureEnv(task="tariff")
    env.reset(options={"scenario": case})
    result = env.step([0.])
    assert result[1] == 0
    assert result[4]["outside_s"] == 0
    env.reset(options={"scenario": case})
    _, reward, _, _, row = env.step([.3])
    assert row["electricity_cost"] == pytest.approx(row["energy_kwh"] * env.tariff.price(0))
    assert reward == pytest.approx(-row["electricity_cost"] - env.tariff.smoothness * .3)


def test_forecast_does_not_reveal_current_load_or_equipment():
    tariff = replace(load_tariff(), ambient_noise_c=0., load_noise_w=0.)
    case = generate(80, initial=22.1, noise_sd=0.)
    changed = replace(case, load=[10_000., *case.load[1:]], plant=replace(case.plant, heat_w=7112.))
    env = TemperatureEnv(task="tariff", tariff=tariff, forecast_steps=24)
    original, _ = env.reset(options={"scenario": case})
    alternative, _ = env.reset(options={"scenario": changed})
    assert original.shape == (78,)
    np.testing.assert_array_equal(original, alternative)
    assert decode_forecast(original, tariff)[0, 2] == pytest.approx(case.load[1])


def test_mpc_avoids_paying_for_unneeded_heat():
    plant = Plant(conductance=0.)
    tariff = replace(load_tariff(), ambient_noise_c=0., load_noise_w=0.)
    case = generate(40, plant=plant, initial=22., noise_sd=0.)
    case = replace(case, load=[0.] * len(case.load))
    env = TemperatureEnv(task="tariff", tariff=tariff, forecast_steps=24)
    obs, _ = env.reset(options={"scenario": case})
    assert ThermalMPC(plant, tariff)(obs) == 0.


def test_paired_statistics_count_independent_cases_not_seed_replicates():
    assert signed_rank([1, 2, 3])["p"] == .25
    rows = [("a", 11, {"cost": 2}, {"cost": 1}), ("a", 29, {"cost": 2}, {"cost": 1}),
            ("b", 11, {"cost": 2}, {"cost": 1})]
    result = paired_summary(rows, "cost")
    assert result["cases"] == 2 and result["pairs"] == 3
    assert result["ci95"] == [1., 1.]

def test_tariff_dashboard_runs_against_the_active_scenario():
    from streamlit.testing.v1 import AppTest

    from environment.scenarios import ROOT

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    run = next(button for button in app.button if button.label == "Run tariff experiment")
    run.click().run()
    assert not app.exception
    case, _, records, traces, _ = app.session_state["tariff_experiment"]
    assert case.identifier == "nominal-30000"
    assert {record["Controller"] for record in records} == {"PID", "Feed-forward PID"}
    assert all("electricity_cost" in row for row in traces)
