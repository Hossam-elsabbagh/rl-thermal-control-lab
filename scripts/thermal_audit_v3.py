"""Check thermal and electricity accounting on v3 development scenarios."""
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from environment.plant import DECISION_SECONDS, HORIZON
from environment.scenarios import read_split
from environment.scenarios_v2 import read_split_v2
from environment.stress_scenarios_v3 import read_stress
from environment.tariff import load_tariff
from environment.temperature_env import FIXED_GOAL, RewardWeights, TemperatureEnv, goal_reward_terms
from scripts.evaluation import write_csv


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/v3"


def audit(task, case):
    env = TemperatureEnv(task=task, supervise=False, goal=FIXED_GOAL,
                         weights=None if task == "goal" else RewardWeights())
    env.reset(options={"scenario": case})
    totals = defaultdict(float)
    rows = 0
    previous = 0.
    try:
        while True:
            request = [1., -.7, 0., -1., .55, 0.][(rows // 3) % 6]
            _, reward, terminated, truncated, info = env.step(np.array([request], dtype=np.float32))
            duration = info["duration_s"]
            heat = info["thermal_w"]
            power = heat / case.plant.efficiency if heat >= 0. else -heat / case.plant.cop
            stored = info["stored_j"]
            transfers = info["envelope_j"] + info["internal_j"] + info["hvac_j"]
            expected_energy = power * duration / 3_600_000
            totals["max_heat_balance_residual_j"] = max(abs(stored - transfers), totals["max_heat_balance_residual_j"])
            totals["max_interval_electricity_error_kwh"] = max(abs(info["energy_kwh"] - expected_energy),
                                                              totals["max_interval_electricity_error_kwh"])
            totals["reconstructed_kwh"] += expected_energy
            totals["max_ramp_excess"] = max(abs(info["applied"] - previous) - case.plant.ramp, totals["max_ramp_excess"])
            totals["max_reward_error"] = max(abs(reward - sum(v for k, v in info.items() if k.startswith("reward_"))),
                                             totals["max_reward_error"])
            if not 0. <= info["outside_s"] <= duration + 1e-8 or not 0. <= duration <= DECISION_SECONDS + 1e-8:
                raise ValueError(f"Invalid thermal time accounting for {case.identifier}")
            if task == "tariff":
                price = env.tariff.price(rows)
                error = abs(price * expected_energy - info["electricity_cost"])
                totals["max_tariff_cost_error"] = max(error, totals["max_tariff_cost_error"])
            rows += 1
            previous = info["applied"]
            if terminated or truncated:
                break
    finally:
        env.close()
    return {"task": task, "scenario": case.identifier, "decisions": rows,
            "terminal_reason": info["end_reason"],
            "max_heat_balance_residual_j": totals["max_heat_balance_residual_j"],
            "max_interval_electricity_error_kwh": totals["max_interval_electricity_error_kwh"],
            "total_electricity_error_kwh": abs(totals["reconstructed_kwh"] - info["cumulative_kwh"]),
            "max_ramp_excess": totals["max_ramp_excess"], "max_reward_error": totals["max_reward_error"],
            "max_tariff_cost_error": totals["max_tariff_cost_error"] if task == "tariff" else None}


def main():
    profiles = {"validation": read_split("validation"), "validation_v2": read_split_v2("validation_v2"),
                "stress_validation_v3": read_stress("validation")}
    rows = [{"split": split, **audit(task, case)} for split, cases in profiles.items()
            for task in ("goal", "study", "tariff") for case in cases]
    fields = ("max_heat_balance_residual_j", "max_interval_electricity_error_kwh",
              "total_electricity_error_kwh", "max_ramp_excess", "max_reward_error", "max_tariff_cost_error")
    maxima = {field: max(r[field] for r in rows if r[field] is not None) for field in fields}
    tolerances = {field: 1e-9 for field in fields} | {"max_heat_balance_residual_j": 1e-5}
    result = {"episodes": len(rows), "decisions": sum(r["decisions"] for r in rows),
              "max_errors": maxima, "tolerances": tolerances}
    passed = all(maxima[field] <= tolerances[field] for field in fields)
    result["passed"] = passed
    write_csv(OUT / "thermal_accounting_episodes.csv", rows)
    (OUT / "thermal_accounting_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tariff_config = json.loads((ROOT / "config/training_tariff_v3.json").read_text(encoding="utf-8"))
    goal_config = json.loads((ROOT / "config/training_v3.json").read_text(encoding="utf-8"))["goal"]
    discount = tariff_config["reference"]["gamma"]
    horizon = 1 / (1 - discount)
    constants = {"decision_seconds": DECISION_SECONDS, "decisions_per_day": HORIZON, "discount": discount,
                 "goal_discount": goal_config["reference"]["gamma"], "sac_discount": tariff_config["sac"]["gamma"],
                 "end_of_day_reward_weight": discount ** (HORIZON - 1), "reward_weight_after_a_full_day": discount ** HORIZON,
                 "effective_discount_horizon_steps": horizon, "effective_discount_horizon_hours": horizon * DECISION_SECONDS / 3600,
                 "goal_settings": asdict(FIXED_GOAL), "safe_waiting_reward": sum(goal_reward_terms(FIXED_GOAL, 1, True, False).values()),
                 "unsafe_reward": sum(goal_reward_terms(FIXED_GOAL, 1, False, False).values()),
                 "terminal_goal_reward": sum(goal_reward_terms(FIXED_GOAL, 1, True, True).values()),
                 "tariff_parameters": asdict(load_tariff())}
    (OUT / "rl_equation_constants.json").write_text(json.dumps(constants, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
