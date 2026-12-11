import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from controllers.normalization import load_normalization, save_normalization
from controllers.ppo_controller import PPOController
from environment.scenarios import ROOT, read_split
from environment.temperature_env import (
    DEFAULT_GOAL, FIXED_GOAL, FIXED_GOAL_VARIANT, GOAL_VARIANT, RewardWeights, TemperatureEnv,
    SHAPED_GOAL, SHAPED_GOAL_VARIANT,
)
from scripts.evaluation import goal_selection_key, selection_key, simulate

VARIANTS = {
    "full_reward": RewardWeights(),
    "no_energy": replace(RewardWeights(), energy=0.),
    "no_variation": replace(RewardWeights(), variation=0.),
}
TRAINING_VARIANTS = VARIANTS | {name: None for name in (GOAL_VARIANT, FIXED_GOAL_VARIANT, SHAPED_GOAL_VARIANT)}
GOALS = {GOAL_VARIANT: DEFAULT_GOAL, FIXED_GOAL_VARIANT: FIXED_GOAL, SHAPED_GOAL_VARIANT: SHAPED_GOAL}


def settings():
    return json.loads((ROOT / "config/training.json").read_text())


def save_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(path)


def load_record(directory):
    return json.loads((directory / "progress.json").read_text(encoding="utf-8"))


def load_best(directory):
    record = load_record(directory)
    return PPOController.load(directory / record["best"])


class ValidationCallback(BaseCallback):
    def __init__(self, directory, validation, interval, budget, seed, variant, mode, previous):
        super().__init__()
        self.directory = directory
        self.validation = validation
        self.interval = interval
        self.budget = budget
        self.seed = seed
        self.variant = variant
        self.mode = mode
        self.previous = previous
        self.best = previous.get("best")
        self.best_key = tuple(previous["best_key"]) if self.best else None
        self.last_step = previous.get("steps", 0)
        self.start = perf_counter()

    def _on_step(self):
        episodes = [info["episode"] for info in self.locals["infos"] if "episode" in info]
        if episodes:
            with (self.directory / "episodes.jsonl").open("a", encoding="utf-8") as handle:
                for episode in episodes:
                    handle.write(json.dumps({"steps": self.num_timesteps, **episode}) + "\n")
        return True

    def _on_rollout_start(self):
        steps = self.model.num_timesteps
        if steps > self.last_step and steps % self.interval == 0:
            self.validate()

    def _on_training_end(self):
        if self.model.num_timesteps > self.last_step:
            self.validate()

    def validate(self):
        steps = self.model.num_timesteps
        norm = self.model.get_vec_normalize_env()
        policy = PPOController(self.model, norm)
        # normalize_obs is read-only. Evaluation never calls the training vec env.
        goal = GOALS.get(self.variant, DEFAULT_GOAL)
        task = "goal" if self.variant in GOALS else "study"
        metrics = [simulate(policy, scenario, False, TRAINING_VARIANTS[self.variant], goal=goal, task=task)[1]
                   for scenario in self.validation]
        key = goal_selection_key(metrics) if self.variant in GOALS else selection_key(metrics)
        checkpoint = f"steps_{steps:07d}"
        path = self.directory / checkpoint
        path.mkdir(exist_ok=True)
        self.model.save(path / "policy.zip")
        if self.variant in (FIXED_GOAL_VARIANT, SHAPED_GOAL_VARIANT):
            save_normalization(norm, path / "normalization.npz")
            save_json(path / "checkpoint.json", {"task": task, "observation_spec": "legacy_goal",
                                                 "observation_size": 18, "reward_mode": goal.reward_mode})
        else:
            norm.save(path / "normalization.pkl")
        if self.best_key is None or key < self.best_key:
            self.best, self.best_key = checkpoint, key
        summary = {"steps": steps, "seed": self.seed, "variant": self.variant, "mode": self.mode,
                   "requested_steps": self.budget, "complete": steps >= self.budget,
                   "latest": checkpoint, "best": self.best, "best_key": list(self.best_key),
                   "seconds": self.previous.get("seconds", 0.) + perf_counter() - self.start,
                   "torch_device": str(self.model.device), "environments": norm.num_envs}
        val = {k: sum(m[k] for m in metrics) / len(metrics)
               for k in ("kwh", "mae", "minutes_outside", "fallback", "return")}
        if self.variant in GOALS:
            val["goal_success_rate"] = sum(m["goal_reached"] for m in metrics) / len(metrics)
        with (self.directory / "validation.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"steps": steps, **val, "key": key}) + "\n")
        save_json(self.directory / "progress.json", summary)
        for name, value in val.items():
            self.logger.record(f"validation/{name}", value)
        self.logger.dump(steps)
        self.last_step = steps
        print(f"{self.variant}/{self.seed} {steps:,}/{self.budget:,}, validation MAE {val['mae']:.3f}", flush=True)


def train(mode, variant, seed, *, resume=False, model_root=None, steps=None, workers=None):
    torch.set_num_threads(1)
    cfg = settings()
    workers = workers or cfg.get("environments", {}).get(mode, 1)
    ppo_config = dict(cfg["ppo"])
    if ppo_config["n_steps"] % workers:
        raise ValueError("The rollout transition budget must be divisible by the environment count.")
    ppo_config["n_steps"] //= workers
    budget = steps or cfg[f"{mode}_steps"]
    if variant in (FIXED_GOAL_VARIANT, SHAPED_GOAL_VARIANT):
        model_root = model_root or ROOT / "models/v2"
        if mode == "quick":
            model_root /= "smoke"
        directory = model_root / variant / f"seed_{seed}"
    else:
        model_root = model_root or ROOT / "models"
        directory = model_root / mode / variant / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    previous = load_record(directory) if (directory / "progress.json").exists() else {}
    if previous and not resume:
        raise ValueError(f"Run exists at {directory}. Use --resume.")
    if previous.get("steps", 0) >= budget:
        return directory
    train_scenarios = read_split("train")
    validation = read_split("validation")
    weights = TRAINING_VARIANTS[variant]
    goal = GOALS.get(variant, DEFAULT_GOAL)
    task = "goal" if variant in GOALS else "study"
    def make_env(rank):
        monitor_file = directory / f"episodes_{previous.get('steps', 0)}_{rank}"
        return lambda: Monitor(TemperatureEnv(train_scenarios, supervise=False, weights=weights, goal=goal, task=task),
                               filename=str(monitor_file))

    vec = DummyVecEnv([make_env(rank) for rank in range(workers)])
    vec.seed(seed + previous.get("steps", 0))
    if previous:
        source = directory / previous["latest"]
        norm = load_normalization(source, vec)
        model = PPO.load(source / "policy.zip", env=norm, device="cpu", n_steps=ppo_config["n_steps"])
    else:
        norm = VecNormalize(vec, norm_obs=True, norm_reward=False, gamma=cfg["ppo"]["gamma"])
        model = PPO("MlpPolicy", norm, seed=seed, device="cpu", verbose=0,
                    tensorboard_log=str(directory / "tensorboard"), **ppo_config)
    interval = cfg["validation_every"] if mode == "full" else 2000
    if variant in GOALS and mode == "quick":
        interval = max(interval, budget // 10)
    callback = ValidationCallback(directory, validation, interval, budget, seed, variant, mode, previous)
    try:
        model.learn(budget - previous.get("steps", 0), callback=callback,
                    reset_num_timesteps=not bool(previous), log_interval=1)
    finally:
        norm.close()
    return directory


def main():
    parser = argparse.ArgumentParser(description="Train PPO with validation-selected checkpoints.")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--variant", choices=tuple(TRAINING_VARIANTS), default=GOAL_VARIANT)
    parser.add_argument("--steps", type=int, help="Override the transition budget per seed.")
    parser.add_argument("--workers", type=int, help="Number of environments batched sequentially by DummyVecEnv.")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for seed in args.seed or (settings()["seeds"] if args.mode == "full" else [settings()["seeds"][0]]):
        train(args.mode, args.variant, seed, resume=args.resume, steps=args.steps, workers=args.workers)


if __name__ == "__main__":
    main()

