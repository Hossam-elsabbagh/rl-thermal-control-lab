import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environment.temperature_env import RewardWeights, TemperatureEnv


class PPOController:
    def __init__(self, model, normalization):
        self.model = model
        self.normalization = normalization

    @classmethod
    def load(cls, directory):
        model = PPO.load(directory / "policy.zip", device="cpu")
        weights = RewardWeights() if model.observation_space.shape == (17,) else None
        normalization = VecNormalize.load(directory / "normalization.pkl",
                                          DummyVecEnv([lambda: TemperatureEnv(weights=weights)]))
        normalization.training = False
        normalization.norm_reward = False
        return cls(model, normalization)

    def reset(self):
        pass

    def __call__(self, observation):
        action, _ = self.model.predict(self.normalization.normalize_obs(observation), deterministic=True)
        return float(np.asarray(action)[0])

