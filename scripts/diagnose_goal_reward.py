"""Replay the legacy PPO and compare early-goal and safe-horizon returns."""
import json
from itertools import product

import torch

from environment.plant import HORIZON
from environment.scenarios import ROOT, read_split
from environment.temperature_env import GOAL_REWARD, SAFE_REWARD
from scripts.evaluation import BASELINES, simulate, write_csv
from scripts.train import load_best, settings


def discounted(rewards, gamma):
    value = 0.
    for reward in reversed(rewards):
        value = reward + gamma * value
    return value


def main():
    torch.set_num_threads(1)
    ppo = load_best(ROOT / "models/quick/goal_reward/seed_11")
    params = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    pid = BASELINES["PID"](**params["PID"])
    gamma = settings()["ppo"]["gamma"]
    records = []
    for split, supervised in product(("validation", "test"), (False, True)):
        for scenario in read_split(split):
            rows, metrics = simulate(ppo, scenario, supervised, None)
            quick, pid_metrics = simulate(pid, scenario, supervised, None)
            win_step = len(quick) if pid_metrics["goal_reached"] else None
            ideal_early = [SAFE_REWARD] * (win_step - 1) + [GOAL_REWARD] if win_step else None
            horizon = [SAFE_REWARD] * HORIZON
            records.append({
                "split": split, "scenario": scenario.identifier, "supervised": supervised,
                "ppo_end": rows[-1]["end_reason"], "ppo_goal_step": len(rows) if metrics["goal_reached"] else None,
                "ppo_discounted_return": discounted([r["reward"] for r in rows], gamma),
                "pid_goal_step": win_step, "pid_discounted_return": discounted([r["reward"] for r in quick], gamma),
                "safe_win_at_pid_step_hypothetical": discounted(ideal_early, gamma) if ideal_early else None,
                "safe_horizon_hypothetical": discounted(horizon, gamma),
            })
    write_csv(ROOT / "results/v2/goal_diagnosis.csv", records)
    for split in ("validation", "test"):
        rows = [row for row in records if row["split"] == split]
        steps = sorted(row["ppo_goal_step"] for row in rows if row["ppo_goal_step"] is not None)
        counts = {end: sum(row["ppo_end"] == end for row in rows)
                  for end in ("goal", "horizon", "catastrophic")}
        print(split, counts, "goal decision indices:", steps)


if __name__ == "__main__":
    main()
