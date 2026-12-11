"""Replay the same thermal power profile against the saved official FMU outputs."""
import json
from dataclasses import replace
from math import isclose, pi, sin

import numpy as np
import pandas as pd

from environment.plant import band_interval, kwh
from environment.scenarios import ROOT, default_plant
from scripts.evaluation import write_csv

OUTPUT = ROOT / "results/accuracy/boptest_reference"


def outside_duration(rows, column, low, high):
    count = 0.
    for left, right in zip(rows, rows[1:]):
        a, b = left[column], right[column]
        dt = right["time_s"] - left["time_s"]
        entry, exit = band_interval(a, b, low, high, dt)
        count += dt - max(0., exit - entry)
    return count / 60


def compare(output):
    reference = pd.read_csv(output / "reference_trace.csv").to_dict("records")
    seconds = [r["time_s"] for r in reference]
    assert seconds == list(range(0, 86401, 50))
    assert all(isclose(r["ambient_k"] - 273.15, 20 + 10 * sin(2 * pi * r["time_s"] / 86400),
                       abs_tol=1e-6) for r in reference)
    assert all(isclose(r["applied_w"], r["command_w"], abs_tol=1e-6) for r in reference)
    plant = replace(default_plant(), capacity=1e6, conductance=100., efficiency=.99, cop=.99)
    start = reference[0]["room_k"] - 273.15
    traces, stats = [], []
    for substeps in (1, 2, 4):
        dt = 50. / substeps
        temp = start
        energy, reference_energy = 0., 0.
        rows = [dict(time_s=0, dt_s=dt, ambient_c=reference[0]["ambient_k"] - 273.15, command_w=0.,
                     project_c=start, reference_c=start, temp_error_c=0., project_input_kwh=0., reference_input_kwh=0.)]
        for left, right in zip(reference, reference[1:]):
            power = right["command_w"]
            for internal in range(substeps):
                time = left["time_s"] + internal * dt
                ambient = 20 + 10 * sin(2 * pi * time / 86400)
                temp = plant.advance(temp, ambient, power, 0., dt)
            energy += kwh(plant.electrical_w(power), 50)
            reference_energy += kwh(right["reference_input_w"], 50)
            truth = right["room_k"] - 273.15
            rows.append(dict(time_s=right["time_s"], dt_s=dt, ambient_c=right["ambient_k"] - 273.15,
                             command_w=power, project_c=temp, reference_c=truth, temp_error_c=temp - truth,
                             project_input_kwh=energy, reference_input_kwh=reference_energy))
        traces.extend(rows)
        errors = np.array([row["temp_error_c"] for row in rows[1:]])
        stats.append(dict(dt_s=dt, points=len(errors), mae_c=float(np.mean(np.abs(errors))),
                          rmse_c=float(np.sqrt(np.mean(errors ** 2))), max_error_c=float(max(np.abs(errors))),
                          project_input_kwh=energy, reference_input_kwh=reference_energy,
                          input_energy_error_kwh=energy - reference_energy,
                          project_outside_minutes=outside_duration(rows, "project_c", 20., 24.),
                          reference_outside_minutes=outside_duration(rows, "reference_c", 20., 24.)))
    assert all(abs(row["input_energy_error_kwh"]) < 1e-8 for row in stats)
    assert stats[2]["rmse_c"] < stats[1]["rmse_c"] < stats[0]["rmse_c"]
    write_csv(output / "aligned_traces.csv", traces)
    write_csv(output / "comparison.csv", stats)
    meta = {"boptest_commit": (output / "source_commit.txt").read_text().strip(),
            "reference_case": "testcase1 / SimpleRC", "initial_c": start, "capacity_j_per_k": 1e6,
            "conductance_w_per_k": 100, "internal_load_w": 0, "band_c": [20, 24],
            "input_energy": "Absolute thermal load divided by 0.99. The FMU categorizes its input as gas power.",
            "reference_step_s": 50, "command_interval_s": 300}
    (output / "comparison_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"BOPTEST audit passed: RMSE {stats[0]['rmse_c']:.6f} C at the project's 50 s solver step.")


if __name__ == "__main__":
    compare(OUTPUT)

