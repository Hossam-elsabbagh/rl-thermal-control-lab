from gymnasium.utils.env_checker import check_env as check_gym
from stable_baselines3.common.env_checker import check_env as check_sb3

from environment.temperature_env import TemperatureEnv

if __name__ == "__main__":
    check_gym(TemperatureEnv(), skip_render_check=True)
    check_sb3(TemperatureEnv())
    print("Gymnasium and Stable-Baselines3 environment checkers passed.")

