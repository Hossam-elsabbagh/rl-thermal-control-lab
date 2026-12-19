"""Replay the released uncertified shutdowns for offline diagnostics."""
import gzip
import json

import numpy as np
import pandas as pd
import torch

from environment.batch_v4 import Bank
from pure_v6.data import ROOT
from pure_v6.simulation import Simulation
from scripts.comfort_control_v6 import ComfortActor, ComfortConfig
from scripts.compare_comfort_v6 import OUT as ARCHIVE
from scripts.comfort_followup_v6 import OUT, released_actors, paired_completed, summarize
from scripts.v4_data import decode


def main():
    torch.set_num_threads(1)
    rows = pd.read_csv(ARCHIVE / "episodes.csv.gz")
    failures = rows[(rows.family == "ood") & (rows.method == "Comfort V6") & rows.uncertified_shutdown]
    index = json.loads((ARCHIVE / "holdout.json").read_text())["ood"]
    cases = {case.identifier: case for case in decode((ROOT / index["path"]).read_bytes())}
    config = ComfortConfig(**json.loads((ARCHIVE / "selection.json").read_text())["config"])
    models = {seed: (actor, recipe) for actor, recipe, seed in released_actors()}
    logs = []
    for row in failures.itertuples():
        actor, recipe = models[row.seed]
        controller = ComfortActor(actor, recipe.forecast, config)
        case = cases[row.scenario]
        simulation = Simulation(Bank([case]), "tariff", [0], recipe.forecast, history=recipe.history)
        for tick in range(288):
            batch = simulation.batch
            indoor, outdoor, load, previous = (float(values[0]) for values in
                                              (batch.t, batch.ambient, batch.load, batch.u))
            valid = bool(simulation.sensor_valid[0])
            requested = controller(torch.from_numpy(simulation.obs))
            estimate = float(controller.room[0] + batch.target[0])
            simulation.step(requested.numpy())
            applied = float(batch.u[0])
            logs.append(dict(scenario=row.scenario, seed=row.seed, kind=row.kind, tick=tick,
                             elapsed_minutes=batch.elapsed[0] / 60, indoor_truth=indoor,
                             outdoor=outdoor, load_truth=load, sensor_valid=valid,
                             observer_usable=not bool(controller.missing[0]), estimate=estimate,
                             estimation_error=estimate-indoor, requested=float(requested[0]),
                             applied=applied, previous_applied=previous,
                             slew_limit_truth=float(batch.ramp[0]),
                             slew_bound=bool(np.isclose(abs(applied-previous), batch.ramp[0])),
                             saturated=bool(np.isclose(abs(applied), 1)),
                             outside_step_minutes=batch.outside[0]/60, shutdown=bool(batch.cat[0])))
            if batch.done[0]:
                if not batch.cat[0] or not np.isclose(batch.elapsed[0]/60, row.minutes):
                    raise ValueError("Released run could not be reproduced")
                break
    OUT.mkdir(parents=True, exist_ok=True)
    trace = pd.DataFrame(logs)
    trace.to_csv(OUT / "historical_shutdown_traces.csv", index=False)
    trace.groupby(["scenario","seed","kind"]).agg(
        shutdown_minutes=("elapsed_minutes","max"), usable_ticks=("observer_usable","sum"),
        max_absolute_estimation_error=("estimation_error",lambda x: x.abs().max()),
        slew_bound_ticks=("slew_bound","sum"), saturated_ticks=("saturated","sum")
    ).to_csv(OUT / "historical_shutdown_summary.csv")
    summarize(rows).to_csv(OUT / "historical_baseline.csv", index=False)
    summarize(paired_completed(rows, "Comfort V6", "PID")).to_csv(OUT / "historical_completed_days.csv", index=False)
    failed = rows[(rows.minutes >= 1440-1e-7) & ~rows.success].copy()
    failed["excursion"] = pd.cut(failed.outside, [14.4, 30, 120, np.inf],
                                 labels=["14.4–30 min","30–120 min",">120 min"])
    failed.groupby(["family","method","kind","excursion"], observed=True).size().rename("runs").to_csv(
        OUT / "historical_completed_failures.csv")


if __name__ == "__main__":
    main()
