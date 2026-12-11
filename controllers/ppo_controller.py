import json

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from environment.temperature_env import TemperatureEnv

from .normalization import load_normalization


class PPOController:
    def __init__(self, model, normalization):
        self.model = model
        self.normalization = normalization

    @classmethod
    def load(cls, directory):
        model = PPO.load(directory / "policy.zip", device="cpu")
        metadata = directory / "checkpoint.json"
        if metadata.is_file():
            spec = json.loads(metadata.read_text(encoding="utf-8"))
            task = spec["task"]
            expected = {"goal": ("legacy_goal", 18), "study": ("legacy_study", 17)}
            if expected.get(task) != (spec["observation_spec"], spec["observation_size"]):
                raise ValueError("Unsupported PPO checkpoint observation specification.")
            if model.observation_space.shape != (spec["observation_size"],):
                raise ValueError("PPO checkpoint metadata does not match the policy.")
        else:
            try:
                task = {(17,): "study", (18,): "goal"}[model.observation_space.shape]
            except KeyError as error:
                raise ValueError("Unknown archived PPO observation shape.") from error
        normalization = load_normalization(directory,
                                          DummyVecEnv([lambda: TemperatureEnv(task=task)]))
        normalization.training = False
        normalization.norm_reward = False
        return cls(model, normalization)

    def reset(self):
        pass

    def __call__(self, observation):
        action, _ = self.model.predict(self.normalization.normalize_obs(observation), deterministic=True)
        return float(np.asarray(action)[0])

