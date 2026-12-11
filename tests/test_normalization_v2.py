from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from controllers.normalization import load_normalization, save_normalization
from environment.temperature_env import TemperatureEnv


def test_npz_round_trip_matches_vecnormalize(tmp_path: Path):
    def make_vector():
        return DummyVecEnv([lambda: TemperatureEnv(task="goal")])

    original = VecNormalize(make_vector(), epsilon=.001, clip_obs=8., norm_reward=False)
    values = original.reset()
    original.step(np.array([[.1]], dtype=np.float32))
    save_normalization(original, tmp_path / "normalization.npz")
    restored = load_normalization(tmp_path, make_vector())
    try:
        np.testing.assert_array_equal(original.normalize_obs(values), restored.normalize_obs(values))
        assert restored.obs_rms.count == original.obs_rms.count
        assert restored.clip_obs == original.clip_obs
    finally:
        original.close()
        restored.close()
