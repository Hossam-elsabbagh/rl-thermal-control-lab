"""Train validation-selected tariff policies without fitting observation normalization."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from environment.scenarios import ROOT, read_split
from environment.tariff import TARIFF_OBSERVATION
from environment.temperature_env import TemperatureEnv
from scripts.evaluation import simulate
from scripts.train import load_record, save_json

ALGORITHMS = {"ppo": PPO, "sac": SAC}


def settings_v2():
    return json.loads((ROOT / "config/training_v2.json").read_text(encoding="utf-8"))


class TariffPolicy:
    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def __call__(self, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        return float(np.asarray(action)[0])

    @classmethod
    def load(cls, directory):
        spec = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
        model = ALGORITHMS[spec["algorithm"]].load(directory / "policy.zip", device="cpu")
        if spec["task"] != "tariff" or model.observation_space.shape != (spec["observation_size"],):
            raise ValueError("Tariff checkpoint metadata does not match the policy.")
        return cls(model)


def selection(metrics):
    return (sum(m["catastrophic"] for m in metrics), sum(not m["successful"] for m in metrics),
            sum(m["minutes_outside"] for m in metrics), sum(m["cost"] for m in metrics))


class Validation(BaseCallback):
    def __init__(self, directory, validation, options, budget, interval, previous, metadata):
        super().__init__()
        self.directory, self.validation, self.options = directory, validation, options
        self.budget, self.interval, self.metadata = budget, interval, metadata
        self.last = previous.get("steps", 0)
        self.best = previous.get("best")
        self.best_key = tuple(previous["best_key"]) if self.best else None
        self.previous_seconds = previous.get("seconds", 0)
        self.start = perf_counter()

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps > self.last and self.num_timesteps % self.interval == 0:
            self.validate()

    def _on_training_end(self):
        if self.model.num_timesteps > self.last:
            self.validate()

    def validate(self):
        steps = self.model.num_timesteps
        policy = TariffPolicy(self.model)
        values = [simulate(policy, case, supervise=False, task="tariff", **self.options)[1]
                  for case in self.validation]
        key = selection(values)
        name = f"steps_{steps:07d}"
        destination = self.directory / name
        destination.mkdir(exist_ok=True)
        self.model.save(destination / "policy.zip")
        save_json(destination / "checkpoint.json",
                  {"observation_size": self.model.observation_space.shape[0], **self.metadata})
        if isinstance(self.model, SAC):
            buffer = self.directory / "latest-replay.pkl"
            temp = self.directory / "working-replay.pkl"
            self.model.save_replay_buffer(temp)
            temp.replace(buffer)
        if self.best_key is None or key < self.best_key:
            self.best, self.best_key = name, key
        value = {"steps": steps, "key": key,
                 **{field: float(np.mean([row[field] for row in values])) for field in
                    ("cost", "kwh", "minutes_outside", "successful", "return")}}
        with (self.directory / "validation.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(value) + "\n")
        save_json(self.directory / "progress.json", {
            "steps": steps, "budget": self.budget, "complete": steps >= self.budget,
            "latest": name, "best": self.best, "best_key": self.best_key,
            "seconds": self.previous_seconds + perf_counter() - self.start, **self.metadata,
        })
        self.last = steps
        print(f"{self.directory.parent.name}/{self.directory.name} {steps:,}/{self.budget:,} "
              f"validation cost={value['cost']:.2f} outside={value['minutes_outside']:.1f} min "
              f"success={value['successful']:.0%}", flush=True)


def run_path(algorithm, seed, smoke, steps_ahead, split_profile="frozen"):
    root = ROOT / ("models/v2/smoke" if smoke else "models/v2")
    suffix = "" if steps_ahead == settings_v2()["forecast_steps"] else f"_{steps_ahead}"
    profile_suffix = "" if split_profile == "frozen" else f"_{split_profile}"
    return root / f"tariff_{algorithm}{suffix}{profile_suffix}" / f"seed_{seed}"


def train(algorithm, seed, *, smoke=False, steps_ahead=24, resume=False, split_profile="frozen"):
    torch.set_num_threads(1)
    cfg = settings_v2()
    budget = cfg["smoke_steps"] if smoke else cfg["steps"]
    options = {"forecast_steps": steps_ahead}
    metadata = {"task": "tariff", "observation_spec": TARIFF_OBSERVATION, "forecast_steps": steps_ahead,
                "algorithm": algorithm, "seed": seed, "split_profile": split_profile, "normalization": "physical"}
    directory = run_path(algorithm, seed, smoke, steps_ahead, split_profile)
    directory.mkdir(parents=True, exist_ok=True)
    previous = load_record(directory) if (directory / "progress.json").is_file() else {}
    if previous and not resume:
        raise ValueError(f"Run already exists at {directory}. Use --resume.")
    if previous.get("steps", 0) >= budget:
        return directory
    if split_profile == "randomized":
        from environment.scenarios_v2 import read_split_v2
        cases, validation = read_split_v2("train_v2"), read_split_v2("validation_v2")
    else:
        cases, validation = read_split("train"), read_split("validation")
    if smoke:
        validation = validation[:2]
    count = cfg["environments"] if algorithm == "ppo" else 1

    def create_env():
        return Monitor(TemperatureEnv(cases, supervise=False, task="tariff", **options))

    vector = DummyVecEnv([create_env for _ in range(count)])
    vector.seed(seed + previous.get("steps", 0))
    cls = ALGORITHMS[algorithm]
    try:
        if previous:
            model = cls.load(directory / previous["latest"] / "policy.zip", env=vector, device="cpu")
            if algorithm == "sac":
                model.load_replay_buffer(directory / "latest-replay.pkl")
        else:
            params = dict(cfg[algorithm])
            if algorithm == "ppo":
                params["n_steps"] //= count
            model = cls("MlpPolicy", vector, seed=seed, device="cpu", **params)
        callback = Validation(directory, validation, options, budget,
                              2000 if smoke else cfg["validation_every"], previous, metadata)
        model.learn(budget - previous.get("steps", 0), callback=callback, reset_num_timesteps=not previous)
    finally:
        vector.close()
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=tuple(ALGORITHMS), default="ppo")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--forecast", type=int, choices=(12, 24), default=24)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--split-profile", choices=("frozen", "randomized"), default="frozen")
    args = parser.parse_args()
    for selected_seed in args.seed or ([11] if args.smoke else settings_v2()["seeds"]):
        train(args.algorithm, selected_seed, smoke=args.smoke, steps_ahead=args.forecast,
              resume=args.resume, split_profile=args.split_profile)
