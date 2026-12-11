"""Train full-budget CPU tariff candidates using development validation scenarios only."""
import argparse
import gzip
import io
import json
from time import perf_counter

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from environment.scenarios import ROOT, read_split
from environment.scenarios_v2 import read_split_v2
from environment.stress_scenarios_v3 import read_stress
from environment.plant import DECISION_SECONDS, HORIZON
from environment.tariff_control_v3 import tariff_environment
from scripts.behavior_cloning_v3 import ActionImitation
from scripts.evaluation import summarize
from scripts.train import save_json
from scripts.train_goal_v3 import append_records
from scripts.train_tariff import selection


MODELS = ROOT / "models/v3/tariff"
RESULTS = ROOT / "results/v3/tariff"
ALGORITHMS = {"ppo": (PPO, "MlpPolicy"), "recurrent_ppo": (RecurrentPPO, "MlpLstmPolicy"),
              "sac": (SAC, "MlpPolicy")}


def save_replay(model, checkpoint):
    temporary = checkpoint / "resume_replay.pkl.gz.writing"
    with gzip.open(temporary, "wb", compresslevel=1) as compressed:
        with io.BufferedWriter(compressed) as stream:
            model.save_replay_buffer(stream)
    temporary.replace(checkpoint / "resume_replay.pkl.gz")


def restore_replay(model, checkpoint):
    with gzip.open(checkpoint / "resume_replay.pkl.gz", "rb") as compressed:
        with io.BufferedReader(compressed) as stream:
            model.load_replay_buffer(stream)


def configuration():
    return json.loads((ROOT / "config/training_tariff_v3.json").read_text(encoding="utf-8"))


def scenarios(profile, role):
    if profile == "frozen":
        return read_split(role)
    if profile == "stress":
        return [*read_split(role), *read_stress(role)]
    if profile == "randomized":
        return read_split_v2(f"{role}_v2")
    raise ValueError(f"Unknown development profile {profile!r}")


class TariffPolicyV3:
    def __init__(self, model, algorithm):
        self.model = model
        self.recurrent = algorithm == "recurrent_ppo"
        self.reset()

    def reset(self):
        self.state = None
        self.episode_start = np.ones(1, dtype=bool)

    def __call__(self, observation):
        if self.recurrent:
            action, self.state = self.model.predict(observation, state=self.state,
                                                   episode_start=self.episode_start, deterministic=True)
            self.episode_start[:] = False
        else:
            action, _ = self.model.predict(observation, deterministic=True)
        return float(action[0])

    @classmethod
    def load(cls, checkpoint):
        metadata = json.loads((checkpoint / "checkpoint.json").read_text())
        algorithm = metadata["algorithm"]
        model = ALGORITHMS[algorithm][0].load(checkpoint / "policy.zip", device="cpu")
        env = tariff_environment(**metadata["environment"])
        if metadata["features"] != env.feature_names or model.observation_space != env.observation_space:
            raise ValueError("Saved tariff observation schema differs from the selected implementation.")
        return cls(model, algorithm), metadata


def tariff_episode(controller, scenario, environment=None, *, supervise=False, tariff=None):
    env = tariff_environment(supervise=supervise, tariff=tariff, **(environment or {}))
    observation, _ = env.reset(options={"scenario": scenario})
    controller.reset()
    rows = []
    try:
        while True:
            action = np.array([controller(observation)], dtype=np.float32)
            observation, _, terminated, truncated, row = env.step(action)
            rows.append(row)
            if terminated or truncated:
                return rows, summarize(rows)
    finally:
        env.close()


class Validation(BaseCallback):
    def __init__(self, model_dir, result_dir, validation, budget, interval, metadata, previous):
        super().__init__()
        self.model_dir, self.result_dir = model_dir, result_dir
        self.validation, self.budget, self.interval = validation, budget, interval
        self.metadata, self.previous = metadata, previous
        self.best = previous.get("best")
        self.best_key = tuple(previous["best_key"]) if self.best else None
        self.last = previous.get("steps", 0)
        self.start = perf_counter()
        self.constraint = metadata.get("constraint")
        self.multiplier = previous.get("comfort_multiplier")
        self.violation_seconds = self.observed_seconds = 0.
        self.imitation = None
        self.imitation_loss = None
        self.last_update = self.last

    def _on_training_start(self):
        if self.metadata.get("imitation_weight") is not None:
            self.imitation = ActionImitation(self.model.observation_space.shape,
                                             weight=self.metadata["imitation_weight"], seed=self.metadata["seed"])
            if self.num_timesteps == 0:
                self.imitation_loss = self.imitation.update(self.model, 0, 200, 1.)
        if self.constraint and self.multiplier is None:
            self.multiplier = self.metadata["environment"]["comfort_weight"]
        if self.multiplier is not None:
            self.training_env.env_method("set_comfort_weight", self.multiplier)

    def _on_step(self):
        if self.constraint:
            for info in self.locals["infos"]:
                uncompleted = HORIZON * DECISION_SECONDS - info["seconds"] if info["end_reason"] == "catastrophic" else 0.
                self.observed_seconds += info["duration_s"] + uncompleted
                self.violation_seconds += info["outside_s"] + uncompleted
        return True

    def update_training_objective(self):
        if self.num_timesteps <= self.last_update:
            return
        self.last_update = self.num_timesteps
        if self.imitation is not None:
            self.imitation_loss = self.imitation.update(self.model, self.num_timesteps, 1, self.imitation.weight)
        if self.constraint == "scheduled":
            progress = self.num_timesteps / self.budget
            self.multiplier = 65. + 195. * progress
        elif self.constraint == "lagrangian" and self.observed_seconds:
            residual = self.violation_seconds / self.observed_seconds - .01
            self.multiplier = float(np.clip(self.multiplier + 12. * residual, 0., 2500.))
        if self.multiplier is not None:
            self.training_env.env_method("set_comfort_weight", self.multiplier)
        self.violation_seconds = self.observed_seconds = 0.

    def _on_rollout_start(self):
        self.update_training_objective()
        if self.num_timesteps >= self.last + self.interval:
            self.checkpoint()
        progress = min(1., 2 * self.num_timesteps / self.budget)
        self.training_env.env_method("set_curriculum_progress", progress)

    def _on_training_end(self):
        self.update_training_objective()
        if self.num_timesteps > self.last:
            self.checkpoint()

    def checkpoint(self):
        steps = self.num_timesteps
        policy = TariffPolicyV3(self.model, self.metadata["algorithm"])
        metrics = []
        for case in self.validation:
            _, metric = tariff_episode(policy, case, self.metadata["environment"])
            metrics.append({"steps": steps, "scenario": case.identifier, **metric})
        key = selection(metrics)
        label = f"steps_{steps:07d}"
        directory = self.model_dir / label
        directory.mkdir(exist_ok=True)
        self.model.save(directory / "policy.zip")
        if self.metadata["algorithm"] == "sac":
            save_replay(self.model, directory)
        save_json(directory / "checkpoint.json", self.metadata)
        if self.best_key is None or key < self.best_key:
            self.best, self.best_key = label, key
        fields = ("cost", "kwh", "minutes_outside", "successful", "catastrophic")
        aggregates = {name: float(np.mean([row[name] for row in metrics])) for name in fields}
        record = {"steps": steps, "expected_steps": self.budget, "best": self.best, "latest": label,
                  "best_key": self.best_key, "validation_scenarios": len(metrics), "key": key,
                  "seconds": self.previous.get("seconds", 0.) + perf_counter() - self.start,
                  "imitation_loss": self.imitation_loss, "comfort_multiplier": self.multiplier,
                  **self.metadata, **aggregates}
        append_records(self.result_dir / "validation_episodes.jsonl", metrics)
        append_records(self.result_dir / "validation.jsonl", [record])
        save_json(self.model_dir / "progress.json", record)
        save_json(self.result_dir / "progress.json", record)
        self.last = steps
        print(f"{self.metadata['variant']} seed {self.metadata['seed']} {steps:,}/{self.budget:,} "
              f"validation cost {record['cost']:.2f}, outside {record['minutes_outside']:.2f} min, "
              f"success {record['successful']:.1%}", flush=True)


def run(variant, seed, budget, smoke, resume):
    cfg = configuration()
    setting = cfg["variants"][variant]
    algorithm = setting.get("algorithm", "ppo")
    is_sac = algorithm == "sac"
    workers = 1 if is_sac else cfg["workers"]
    params = cfg["sac"] if is_sac else cfg["reference"] | setting.get("ppo", {})
    rollout = params.get("n_steps", 1)
    if budget <= 0 or budget % rollout or rollout % workers:
        raise ValueError(f"Budget must be a positive multiple of {rollout:,} transitions.")
    category = "smoke" if smoke else f"candidate_{budget}"
    model_dir = MODELS / category / variant / f"seed_{seed}"
    result_dir = RESULTS / category / variant / f"seed_{seed}"
    if not smoke:
        proof = RESULTS / "smoke" / variant / f"seed_{seed}" / "progress.json"
        if not proof.exists():
            raise ValueError("Complete the variant and seed smoke first.")
        sm = json.loads(proof.read_text())
        if sm["steps"] != cfg["smoke_steps"] or not sm.get("checkpoint_reloaded"):
            raise ValueError("The smoke must complete at the configured budget and reload successfully.")
    for directory in (model_dir, result_dir):
        directory.mkdir(parents=True, exist_ok=True)
    progress_path = model_dir / "progress.json"
    previous = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    if previous and not resume:
        raise ValueError(f"Use --resume for {model_dir}")
    if previous.get("steps") == budget:
        if smoke:
            checkpoint = model_dir / previous["latest"]
            policy, _ = TariffPolicyV3.load(checkpoint)
            if is_sac:
                restore_replay(policy.model, checkpoint)
            save_json(result_dir / "progress.json", previous | {"checkpoint_reloaded": True})
        return
    profile = setting.get("profile", "randomized")
    environment = setting.get("environment", {})
    model_class, policy_name = ALGORITHMS[algorithm]
    train_cases = scenarios(profile, "train")
    validation = scenarios(profile, "validation")
    vector = DummyVecEnv([lambda: Monitor(tariff_environment(train_cases, **environment))] * workers)
    torch.set_num_threads(1)
    if not is_sac:
        params["n_steps"] //= workers
    if algorithm == "recurrent_ppo":
        params["policy_kwargs"] = params["policy_kwargs"] | {"lstm_hidden_size": 32}
    metadata = {"task": "tariff", "algorithm": algorithm, "variant": variant, "seed": seed,
                "profile": profile, "environment": environment, "oracle_only": environment.get("oracle", False),
                "features": vector.env_method("get_wrapper_attr", "feature_names")[0],
                **{key: setting[key] for key in ("constraint", "imitation_weight") if key in setting}}
    try:
        if previous:
            checked, archive = TariffPolicyV3.load(model_dir / previous["latest"])
            if archive != metadata:
                raise ValueError("Current configuration differs from the saved checkpoint.")
            model = checked.model
            model.set_env(vector)
            if is_sac:
                restore_replay(model, model_dir / previous["latest"])
        else:
            model = model_class(policy_name, vector, seed=seed, device="cpu", **params)
        vector.seed(seed + previous.get("steps", 0))
        cb = Validation(model_dir, result_dir, validation, budget, 2000 if smoke else cfg["validation_every"],
                        metadata, previous)
        print(f"Starting {variant}, seed {seed}, {budget:,} CPU transitions ({category})", flush=True)
        model.learn(budget - previous.get("steps", 0), callback=cb, reset_num_timesteps=not bool(previous))
        if smoke:
            record = json.loads(progress_path.read_text())
            checkpoint = model_dir / record["latest"]
            policy, _ = TariffPolicyV3.load(checkpoint)
            if is_sac:
                restore_replay(policy.model, checkpoint)
            tariff_episode(policy, validation[0], environment)
            save_json(result_dir / "progress.json", record | {"checkpoint_reloaded": True})
    finally:
        vector.close()


def main():
    cfg = configuration()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=cfg["variants"], action="append", required=True)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.smoke and args.steps is not None:
        parser.error("Smoke uses the configured transition budget.")
    budget = cfg["smoke_steps"] if args.smoke else (args.steps or cfg["full_steps"])
    seeds = args.seed or cfg["seeds"]
    if not args.smoke:
        history = json.loads((ROOT / "results/v3/cpu_budget.json").read_text())
        floor = history["tariff_cpu_observed_seconds"]
        if any(cfg["variants"][name].get("algorithm") == "sac" for name in args.variant):
            audit = ROOT / "results/v3/sac_resume_verification.json"
            if audit.exists():
                measure = json.loads(audit.read_text(encoding="utf-8"))
                steps = measure["completed_transitions"] - measure["restored_transitions"]
                timed_steps = max(budget - cfg["sac"]["learning_starts"], 0)
                estimate = measure["resumed_segment_seconds"] / steps * timed_steps * len(seeds) / 3600
                source = "Timed v3 SAC smoke segment after warm-up"
            else:
                estimate = history["sac_4000_steps_measured_seconds"] * budget / cfg["smoke_steps"] * len(seeds) / 3600
                source = "Archived SAC smoke"
            print(f"{source} projects about {estimate:.2f} CPU hours across {len(seeds)} seeds. "
                  "Full-run speed is unmeasured.", flush=True)
        scale = budget / cfg["full_steps"] * len(seeds) * len(args.variant) / 3600
        if any(cfg["variants"][name].get("algorithm", "ppo") == "ppo" for name in args.variant):
            print(f"Archived feed-forward PPO projects {min(floor) * scale:.2f} to {max(floor) * scale:.2f} hours "
                  "sequentially for a PPO variant at this transition count.", flush=True)
        if any(cfg["variants"][name].get("algorithm") == "recurrent_ppo" for name in args.variant):
            source = RESULTS / f"candidate_{cfg['full_steps']}" / "randomized_recurrent"
            records = (json.loads(path.read_text(encoding="utf-8")) for path in source.glob("seed_*/progress.json"))
            observed = [row["seconds"] for row in records if row["steps"] == cfg["full_steps"]]
            if observed:
                print(f"Observed v3 randomized RecurrentPPO projects {min(observed) * scale:.2f} to "
                      f"{max(observed) * scale:.2f} hours sequentially for one recurrent variant.", flush=True)
            else:
                print("A completed v3 recurrent timing is not available yet.", flush=True)
    for variant in args.variant:
        for seed in seeds:
            run(variant, seed, budget, args.smoke, args.resume)


if __name__ == "__main__":
    main()