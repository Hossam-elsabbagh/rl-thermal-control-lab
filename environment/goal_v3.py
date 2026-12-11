"""Goal experiments that leave the archive's reward and scenarios unchanged."""
from dataclasses import replace

from gymnasium import Env

from environment.temperature_env import FIXED_GOAL, SHAPED_GOAL, TemperatureEnv


class GoalEnvV3(TemperatureEnv):
    def __init__(self, scenarios=None, *, supervise=False, shaped=False,
                 goal_bonus_scale=1., unsafe_scale=1., curriculum=False):
        goal = SHAPED_GOAL if shaped else FIXED_GOAL
        super().__init__(scenarios, supervise=supervise, task="goal", goal=goal)
        if goal_bonus_scale <= 0 or unsafe_scale <= 0:
            raise ValueError("Goal bonus and unsafe penalty scales must be positive.")
        self.goal_bonus_scale = goal_bonus_scale
        self.unsafe_scale = unsafe_scale
        self.curriculum = curriculum
        self.curriculum_progress = 0.

    def set_curriculum_progress(self, progress):
        self.curriculum_progress = progress

    def reset(self, *, seed=None, options=None):
        if options or not self.curriculum or not self.scenarios:
            return super().reset(seed=seed, options=options)
        if seed is not None:
            # Seed Gym's RNG before drawing the training-only scenario.
            Env.reset(self, seed=seed)
        case = self.scenarios[int(self.np_random.integers(len(self.scenarios)))]
        fraction = min(1., .25 + .75 * self.curriculum_progress)
        start = self.goal.target + fraction * (case.initial - self.goal.target)
        return super().reset(options={"scenario": replace(case, initial=start)})

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        for name, scale in (("reward_goal", self.goal_bonus_scale), ("reward_unsafe", self.unsafe_scale)):
            change = info[name] * (scale - 1.)
            reward += change
            info[name] += change
        info["reward"] = reward
        return observation, reward, terminated, truncated, info
