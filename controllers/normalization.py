"""Persist VecNormalize statistical state as numeric arrays."""
from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import VecNormalize


PARAMETERS = ("clip_obs", "clip_reward", "gamma", "epsilon", "norm_obs", "norm_reward")


def save_normalization(norm, destination):
    destination = Path(destination)
    fields = {key: getattr(norm, key) for key in PARAMETERS}
    for name in ("obs_rms", "ret_rms"):
        stat = getattr(norm, name)
        for key in ("mean", "var", "count"):
            fields[f"{name}_{key}"] = getattr(stat, key)
    temp = destination.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez(out, **fields)
    temp.replace(destination)


def load_normalization(directory, env):
    path = directory / "normalization.npz"
    if not path.is_file():
        return VecNormalize.load(directory / "normalization.pkl", env)
    with np.load(path, allow_pickle=False) as src:
        config = {key: src[key].item() for key in PARAMETERS}
        norm = VecNormalize(env, **config)
        for name in ("obs_rms", "ret_rms"):
            stat = getattr(norm, name)
            for key in ("mean", "var", "count"):
                value = src[f"{name}_{key}"].copy()
                if np.shape(value) != np.shape(getattr(stat, key)) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid normalization array {name}_{key}")
                if key in ("var", "count") and (value < 0).any():
                    raise ValueError(f"Negative normalization statistic {name}_{key}")
                setattr(stat, key, value.item() if value.ndim == 0 else value)
    return norm
