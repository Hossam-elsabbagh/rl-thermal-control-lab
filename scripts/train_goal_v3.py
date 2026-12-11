"""CPU-only, resumable validation runs for the v3 goal variants."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from controllers.normalization import load_normalization, save_normalization
from controllers.ppo_controller import PPOController
from environment.goal_v3 import GoalEnvV3
from environment.scenarios import ROOT, read_split
from environment.temperature_env import FIXED_GOAL
from scripts.evaluation import goal_selection_key, simulate
from scripts.train import save_json


MODELS = ROOT / "models/v3"
RESULTS = ROOT / "results/v3"
TRAIN_METRICS = ("value_loss", "explained_variance", "entropy_loss", "std", "approx_kl", "clip_fraction")


def configuration():
    return json.loads((ROOT / "config/training_v3.json").read_text(encoding="utf-8-sig"))["goal"]


def append_records(destination, rows):
    if rows:
        with destination.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False) + "\n")


def check_checkpoint(directory):
    policy = PPOController.load(directory)
    if policy.model.num_timesteps <= 0:
        raise ValueError("Checkpoint did not contain a trained model.")
    policy.normalization.close()


def evaluate(model, normalization, scenarios):
    policy = PPOController(model, normalization)
    return [simulate(policy, case, False, None, goal=FIXED_GOAL, task="goal")[1] for case in scenarios]


class GoalCallback(BaseCallback):
    def __init__(self, model_dir, result_dir, validation, interval, budget, variant, seed, previous):
        super().__init__()
        self.model_dir = model_dir
        self.result_dir = result_dir
        self.validation = validation
        self.interval = interval
        self.budget = budget
        self.variant = variant
        self.seed = seed
        self.previous = previous
        self.entropy_start = configuration()["variants"][variant].get("entropy_start")
        self.last = previous.get("steps", 0)
        self.last_log = self.last
        self.best = previous.get("best")
        self.best_key = tuple(previous["best_key"]) if self.best else None
        self.start = perf_counter()
        self.rewards = []
        self.raw_rewards = []
        self.episodes = []

    def _on_rollout_end(self):
        if self.entropy_start is not None:
            self.model.ent_coef = self.entropy_start * max(0., 1. - self.num_timesteps / self.budget)

    def _on_rollout_start(self):
        self.record_rollout()
        if self.num_timesteps >= self.last + self.interval:
            self.checkpoint()
        self.update_curriculum()

    def _on_step(self):
        self.rewards.extend(self.locals["rewards"])
        self.raw_rewards.extend(self.model.get_vec_normalize_env().get_original_reward())
        self.episodes.extend({"steps": self.num_timesteps, **info["episode"]}
                             for info in self.locals["infos"] if "episode" in info)
        return True

    def update_curriculum(self):
        progress = min(1., 2 * self.num_timesteps / self.budget)
        self.training_env.env_method("set_curriculum_progress", progress)

    def _on_training_end(self):
        self.record_rollout()
        if self.num_timesteps > self.last:
            self.checkpoint()

    def record_rollout(self):
        if not self.rewards or self.num_timesteps <= self.last_log:
            return
        returns = [row["r"] for row in self.episodes]
        row = {"steps": self.num_timesteps, "reward_mean": float(np.mean(self.rewards)),
               "reward_std": float(np.std(self.rewards)), "raw_reward_mean": float(np.mean(self.raw_rewards)),
               "raw_reward_std": float(np.std(self.raw_rewards)), "episode_returns": len(returns)}
        for percentile in (10, 50, 90):
            row[f"episode_return_p{percentile}"] = float(np.percentile(returns, percentile)) if returns else None
        for name in TRAIN_METRICS:
            value = self.logger.name_to_value.get(f"train/{name}")
            row[name] = float(value) if value is not None and np.isfinite(value) else None
        append_records(self.result_dir / "diagnostics.jsonl", [row])
        append_records(self.result_dir / "episodes.jsonl", self.episodes)
        self.last_log = self.num_timesteps
        self.rewards.clear()
        self.raw_rewards.clear()
        self.episodes.clear()

    def checkpoint(self):
        steps = self.num_timesteps
        normalization = self.model.get_vec_normalize_env()
        metrics = evaluate(self.model, normalization, self.validation)
        # Use a win-first ranking for T1, followed by the existing stability tie-breakers.
        safety_key = goal_selection_key(metrics)
        key = (safety_key[1], safety_key[0], *safety_key[2:])
        label = f"steps_{steps:07d}"
        directory = self.model_dir / label
        directory.mkdir(exist_ok=True)
        self.model.save(directory / "policy.zip")
        save_normalization(normalization, directory / "normalization.npz")
        save_json(directory / "checkpoint.json", {"task": "goal", "observation_spec": "legacy_goal",
                                                 "observation_size": 18})
        if self.best_key is None or key < self.best_key:
            self.best, self.best_key = label, key
        record = {"steps": steps, "variant": self.variant, "seed": self.seed,
                  "expected_steps": self.budget, "best": self.best, "latest": label,
                  "best_key": self.best_key, "seconds": self.previous.get("seconds", 0.) + perf_counter() - self.start,
                  "validation_wins": -key[0], "validation_scenarios": len(metrics),
                  "validation_catastrophic": key[1], "device": str(self.model.device)}
        append_records(self.result_dir / "validation.jsonl", [record])
        save_json(self.model_dir / "progress.json", record)
        save_json(self.result_dir / "progress.json", record)
        self.last = steps
        print(f"{self.variant} seed {self.seed}: {steps:,}/{self.budget:,}, "
              f"{-key[0]}/{len(metrics)} validation wins, {key[1]} catastrophic", flush=True)


def run(variant, seed, budget, smoke, resume, stage="candidate"):
    cfg = configuration()
    setting = cfg["variants"][variant]
    algorithm = cfg["reference"] | setting.get("ppo", {})
    rollout = algorithm["n_steps"]
    if budget <= 0 or budget % rollout or rollout % cfg["workers"]:
        raise ValueError(f"Budget must be a positive multiple of {rollout:,} transitions.")
    category = "smoke" if smoke else f"{stage}_{budget}"
    model_dir = MODELS / "goal" / category / variant / f"seed_{seed}"
    result_dir = RESULTS / "goal" / category / variant / f"seed_{seed}"
    if not smoke:
        smoke_dir = RESULTS / "goal/smoke" / variant / f"seed_{seed}"
        if not (smoke_dir / "progress.json").is_file():
            raise ValueError(f"Run the {cfg['smoke_steps']:,}-step smoke for this variant and seed first.")
        smoke_record = json.loads((smoke_dir / "progress.json").read_text())
        if smoke_record["steps"] != cfg["smoke_steps"] or not smoke_record.get("checkpoint_reloaded"):
            raise ValueError("The smoke must complete at its configured budget and reload its checkpoint.")
    for directory in (model_dir, result_dir):
        directory.mkdir(parents=True, exist_ok=True)
    progress_path = model_dir / "progress.json"
    previous = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
    if previous and not resume:
        raise ValueError(f"Use --resume for existing run {model_dir}")
    if previous.get("steps", 0) == budget:
        if smoke:
            check_checkpoint(model_dir / previous["latest"])
            save_json(result_dir / "progress.json", previous | {"checkpoint_reloaded": True})
        return
    print(f"Starting {variant}, seed {seed}, {budget:,} CPU transitions ({category})", flush=True)
    torch.set_num_threads(1)
    training = read_split("train")
    validation = read_split("validation")
    options = setting.get("environment", {})

    def make_env():
        return Monitor(GoalEnvV3(training, **options))

    vector = DummyVecEnv([make_env] * cfg["workers"])
    algorithm["n_steps"] //= cfg["workers"]
    model_seed = seed + 530_000 if stage == "confirm" and not smoke else seed
    if previous:
        checkpoint = model_dir / previous["latest"]
        normalization = load_normalization(checkpoint, vector)
        model = PPO.load(checkpoint / "policy.zip", env=normalization, device="cpu")
    else:
        normalization = VecNormalize(vector, norm_obs=True, norm_reward=setting.get("normalize_reward", False),
                                     gamma=algorithm["gamma"])
        model = PPO("MlpPolicy", normalization, seed=model_seed, device="cpu", **algorithm)
    vector.seed(model_seed + previous.get("steps", 0))
    callback = GoalCallback(model_dir, result_dir, validation, 2000 if smoke else cfg["validation_every"],
                            budget, variant, seed, previous)
    try:
        model.learn(budget - previous.get("steps", 0), callback=callback,
                    reset_num_timesteps=not bool(previous), log_interval=1)
        if smoke:
            record = json.loads(progress_path.read_text())
            check_checkpoint(model_dir / record["latest"])
            save_json(result_dir / "progress.json", record | {"checkpoint_reloaded": True})
    finally:
        normalization.close()


def main():
    cfg = configuration()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=cfg["variants"], action="append", required=True)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--stage", choices=("candidate", "confirm"), default="candidate")
    args = parser.parse_args()
    if args.smoke and (args.steps is not None or args.stage != "candidate"):
        parser.error("Smoke uses the configured budget and candidate stage.")
    budget = cfg["smoke_steps"] if args.smoke else (args.steps or cfg["full_steps"])
    seeds = args.seed or cfg["seeds"]
    if not args.smoke:
        observed = json.loads((RESULTS / "cpu_budget.json").read_text())["goal_cpu_observed_seconds"]
        scale = budget / cfg["full_steps"] * len(seeds) * len(args.variant) / 3600
        print(f"Estimated sequential CPU time: {min(observed) * scale:.2f} to {max(observed) * scale:.2f} hours "
              "(archived PPO timings scaled by transitions, measured v3 runtime may differ).", flush=True)
    for variant in args.variant:
        for seed in seeds:
            run(variant, seed, budget, args.smoke, args.resume, args.stage)


if __name__ == "__main__":
    main()
