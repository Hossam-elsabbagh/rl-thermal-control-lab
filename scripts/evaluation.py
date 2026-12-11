import csv
from itertools import product
from math import sqrt

import numpy as np

from controllers import PID, Thermostat
from environment.plant import HORIZON, DECISION_SECONDS
from environment.temperature_env import DEFAULT_GOAL, RewardWeights, TemperatureEnv

DAY = HORIZON * DECISION_SECONDS


def simulate(controller, scenario, supervise=True, weights=RewardWeights(), *, goal=DEFAULT_GOAL, task=None, **task_options):
    env = TemperatureEnv(supervise=supervise, weights=weights, goal=goal, task=task, **task_options)
    obs, _ = env.reset(options={"scenario": scenario})
    controller.reset()
    rows = []
    while True:
        obs, _, terminated, truncated, row = env.step(np.array([controller(obs)], dtype=np.float32))
        rows.append(row)
        if terminated or truncated:
            return rows, summarize(rows)


def summarize(rows):
    elapsed = rows[-1]["seconds"]
    durations = [r["duration_s"] for r in rows]
    actions = [r["applied"] for r in rows]
    modes = [int(a > 0) - int(a < 0) for a in actions]
    errors = [r["temperature"] - r["target"] for r in rows]
    outside = sum(r["outside_s"] for r in rows)
    mae = sum(abs(e) * d for e, d in zip(errors, durations)) / elapsed if elapsed else float("nan")
    rmse = sqrt(sum(e ** 2 * d for e, d in zip(errors, durations)) / elapsed) if elapsed else float("nan")
    changes = sum(a != b for a, b in zip([0, *modes], modes))
    breach_edges = sum(r["violation"] and (i == 0 or not rows[i - 1]["violation"])
                       for i, r in enumerate(rows))
    recovery = []
    breach_started = None
    for row in rows:
        if row["violation"] and breach_started is None:
            breach_started = row["seconds"] - row["duration_s"]
        if not row["violation"] and breach_started is not None:
            recovery.append((row["seconds"] - breach_started) / 60)
            breach_started = None
    result = {
        "mae": mae, "rmse": rmse, "minutes_safe": (elapsed - outside) / 60,
        "pct_safe": 100 * (elapsed - outside) / elapsed if elapsed else float("nan"),
        "minutes_outside": outside / 60, "max_deviation": max(r["severity"] for r in rows),
        "overshoot": max(0., *errors), "worst_recovery_min": max(recovery, default=None),
        "unrecovered": breach_started is not None,
        "kwh": rows[-1]["cumulative_kwh"], "peak_w": max(r["electrical_w"] for r in rows),
        "variation": sum(abs(a - b) for a, b in zip([0., *actions], actions)),
        "mode_changes": changes, "changes_per_hour": changes * 3600 / elapsed if elapsed else float("nan"),
        "saturation_pct": 100 * sum(d for a, d in zip(actions, durations) if abs(a) >= .999) / elapsed if elapsed else float("nan"),
        "violation_count": breach_edges, "fallback": sum(r["safety_override"] for r in rows),
        "catastrophic": rows[-1]["end_reason"] == "catastrophic", "completed": rows[-1]["truncated"],
        "hours": elapsed / 3600, "return": sum(r["reward"] for r in rows),
    }
    for mode, name in [(-1, "cooling"), (0, "idle"), (1, "heating")]:
        result[f"{name}_min"] = sum(s for m, s in zip(modes, durations) if m == mode) / 60
    result["successful"] = result["completed"] and mae <= .8 and outside <= .01 * DAY
    if "electricity_cost" in rows[-1]:
        result.update(cost=sum(row["electricity_cost"] for row in rows),
                      successful=result["completed"] and outside <= .01 * DAY)
    if "goal_reached" in rows[-1]:
        won = rows[-1]["goal_reached"]
        result.update(successful=won, goal_reached=won, minutes_to_goal=elapsed / 60 if won else None,
                      longest_goal_hold_s=max(row["goal_hold_s"] for row in rows))
    return result


def goal_selection_key(metrics):
    return (
        sum(m["catastrophic"] for m in metrics),
        -sum(m["goal_reached"] for m in metrics),
        sum(m["minutes_outside"] for m in metrics),
        -sum(m["longest_goal_hold_s"] for m in metrics),
        sum(m["minutes_to_goal"] or 0. for m in metrics),
    )


def selection_key(metrics):
    return (
        sum(not m["completed"] for m in metrics),
        sum(not m["successful"] for m in metrics),
        sum(m["minutes_outside"] for m in metrics),
        sum(m["mae"] if np.isfinite(m["mae"]) else 1000 for m in metrics),
        sum(m["kwh"] for m in metrics),
    )


def savings(baseline, candidate):
    comparable = (
        baseline["successful"] and candidate["successful"]
        and candidate["minutes_outside"] <= baseline["minutes_outside"] + 1e-8
        and candidate["max_deviation"] <= baseline["max_deviation"] + 1e-8
        and candidate["mae"] <= baseline["mae"] + .15
    )
    if comparable and baseline["kwh"] > 0:
        return 100 * (baseline["kwh"] - candidate["kwh"]) / baseline["kwh"]
    return None


def unattainable_minutes(scenario):
    """Optimistic reachable envelope ignores ramp and sensor constraints."""
    p = scenario.plant
    cold = hot = scenario.initial
    dt = DECISION_SECONDS / p.substeps
    seconds = 0.
    for ambient, load in zip(scenario.ambient[:HORIZON], scenario.load[:HORIZON]):
        for _ in range(p.substeps):
            cold = p.advance(cold, ambient, -p.cool_w, load, dt)
            hot = p.advance(hot, ambient, p.heat_w, load, dt)
            if cold > p.upper or hot < p.lower:
                seconds += dt
    return seconds / 60


BASELINES = {"Thermostat": Thermostat, "PID": PID}


def tune(scenarios):
    candidates = {
        "Thermostat": (dict(on=on, off=off, power=power)
                       for on, off, power in product((.25, .5, .8, 1.2), (0., .15, .3), (.55, .8, 1.))
                       if off < on),
        "PID": (dict(kp=kp, ki=ki, kd=kd, filter_time_h=.15)
                for kp, ki, kd in product((.28, .55, .9, 1.4, 2.), (.08, .25, .65, 1.2), (0., .025, .08))),
    }
    selected = {}
    trials = []
    for name, grid in candidates.items():
        best = None
        for params in grid:
            metrics = [simulate(BASELINES[name](**params), s, supervise)[1]
                       for supervise, s in product((False, True), scenarios)]
            key = selection_key(metrics)
            trials.append({"controller": name, **params, **dict(zip(
                ("incomplete", "unsuccessful", "outside_min_sum", "mae_sum", "kwh_sum"), key))})
            if best is None or key < best:
                best, selected[name] = key, params
    return selected, trials


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, columns)
        writer.writeheader()
        writer.writerows(rows)

