from dataclasses import replace
from math import exp

import pytest

from environment.scenarios import default_plant, read_split
from scripts.accuracy import exact_temperature, parameter_cases
from scripts.compare_boptest import outside_duration


def test_exact_temperature_at_one_time_constant():
    plant = default_plant()
    seconds = plant.capacity / plant.conductance
    assert exact_temperature(plant, 25., 15., 0., 0., seconds) == pytest.approx(15. + 10. / exp(1.))
    assert exact_temperature(plant, 25., 15., 0., 0., 0.) == 25.
    insulated = replace(plant, conductance=0.)
    assert exact_temperature(insulated, 20., 15., 1800., 0., 1000.) == pytest.approx(21.)


def test_weather_balance_and_reproducibility():
    cases, rows = parameter_cases(32)
    assert (cases, rows) == parameter_cases(32)
    expected = {case.identifier for case in read_split("test")}
    assert {row["source_scenario"] for row in rows} == expected
    assert all(sum(row["source_scenario"] == key for row in rows) == 2 for key in expected)
    assert all(.7 <= row["conductance_factor"] <= 1.3 and 2.4 <= row["cop"] <= 4. for row in rows)
    with pytest.raises(ValueError):
        parameter_cases(31)


def test_interpolated_crossing_handles_both_directions():
    trace = [{"time_s": 0., "temp": 19.}, {"time_s": 60., "temp": 25.}, {"time_s": 120., "temp": 19.}]
    assert outside_duration(trace, "temp", 20., 24.) == pytest.approx(2 / 3)

