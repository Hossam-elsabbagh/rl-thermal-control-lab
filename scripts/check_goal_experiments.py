"""Audit the Goal challenge on the saved test splits and dashboard presets."""
import json
from dataclasses import replace
from itertools import product
from math import isclose

import torch

from environment.plant import DECISION_SECONDS
from environment.scenarios import ROOT, STRESSES, default_plant, generate, read_split
from environment.temperature_env import DEFAULT_GOAL, GOAL_REWARD, SAFE_REWARD, UNSAFE_REWARD, GoalSettings
from scripts.evaluation import BASELINES, simulate, write_csv
from scripts.train import load_best


def audit(controllers, scenarios, goal):
    results = []
    for (name, controller), supervised, scenario in product(controllers.items(), (False, True), scenarios):
        rows, metrics = simulate(controller, scenario, supervised, weights=None, goal=goal)
        for row in rows:
            duration = row["duration_s"]
            assert 0 <= row["outside_s"] <= duration <= DECISION_SECONDS + 1e-8
            expected = GOAL_REWARD if row["goal_reached"] else UNSAFE_REWARD if row["violation"] else SAFE_REWARD
            assert row["reward"] == expected
            assert row["goal_required_s"] == goal.hold_seconds
            assert isclose(row["energy_kwh"], row["electrical_w"] * duration / 3_600_000, abs_tol=1e-10)
            heat = row["envelope_j"] + row["internal_j"] + row["hvac_j"]
            assert isclose(row["stored_j"], heat, abs_tol=1e-5)
        last = rows[-1]
        assert last["terminated"] != last["truncated"]
        assert isclose(metrics["kwh"], sum(row["energy_kwh"] for row in rows), abs_tol=1e-10)
        if last["goal_reached"]:
            assert last["end_reason"] == "goal" and last["goal_hold_s"] == goal.hold_seconds
        results.append({"scenario": scenario.identifier, "supervised": supervised, "controller": name,
                        "end_reason": last["end_reason"], **metrics})
    return results


def main():
    torch.set_num_threads(1)
    params = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    controllers = {name: factory(**params[name]) for name, factory in BASELINES.items()}
    controllers["PPO"] = load_best(ROOT / "models/quick/goal_reward/seed_11")
    output = ROOT / "results/goal_challenge"
    for split, filename in (("test", "episodes.csv"), ("robustness", "robustness_episodes.csv")):
        rows = audit(controllers, read_split(split), DEFAULT_GOAL)
        write_csv(output / filename, rows)
        print(f"{split}: audited {len(rows)} episodes", flush=True)

    custom = GoalSettings((18., 26.), (22.5, 23.5), 450.)
    presets = []
    for (label, goal), weather in product((("Default", DEFAULT_GOAL), ("Custom", custom)),
                                          ("Mixed", "Cool", "Mild", "Hot")):
        plant = replace(default_plant(), target=goal.target, lower=goal.safe_band[0], upper=goal.safe_band[1])
        scenarios = [generate(42, kind, plant=plant, weather=weather) for kind in ("nominal", *STRESSES)]
        presets.extend({"settings": label, "weather": weather, **row} for row in audit(controllers, scenarios, goal))
    write_csv(output / "preset_matrix.csv", presets)
    print(f"Dashboard goal presets: audited {len(presets)} episodes", flush=True)


if __name__ == "__main__":
    main()
