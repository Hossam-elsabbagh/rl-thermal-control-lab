"""Backfill portable metadata and numeric normalizers for locally trained v2 goal models."""
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from controllers.normalization import save_normalization
from environment.scenarios import ROOT
from environment.temperature_env import TemperatureEnv
from scripts.train import GOALS, save_json


def main():
    converted = 0
    for policy in (ROOT / "models/v2").glob("**/goal_reward_*/seed_*/steps_*/policy.zip"):
        directory = policy.parent
        variant = directory.parent.parent.name
        legacy = directory / "normalization.pkl"
        if legacy.is_file() and not (directory / "normalization.npz").is_file():
            env = DummyVecEnv([lambda: TemperatureEnv(task="goal")])
            try:
                save_normalization(VecNormalize.load(legacy, env), directory / "normalization.npz")
            finally:
                env.close()
            converted += 1
        metadata = directory / "checkpoint.json"
        if not metadata.is_file():
            save_json(metadata, {"task": "goal", "observation_spec": "legacy_goal",
                                 "observation_size": 18, "reward_mode": GOALS[variant].reward_mode})
    print(f"Created {converted} numeric goal normalizers. Archived pickles remain local.")


if __name__ == "__main__":
    main()
