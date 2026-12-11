"""Residual and nominal safety experiments for the tariff task."""
import gymnasium as gym
import numpy as np

from controllers.tariff import FeedForwardPID, ThermalMPC
from environment.plant import DECISION_SECONDS
from environment.tariff import BASE_FEATURES, FORECAST_WIDTH, decode_forecast
from environment.tariff_v3 import TariffEnvV3


def nominal_projection(plant, observation, tariff, proposed, margin=.15):
    """Project onto the feasible next-temperature interval of the nominal plant."""
    measured = 22. + 10. * observation[0]
    previous = float(observation[1])
    if not observation[2]:
        return plant.limit(0., previous)
    _, ambient, load = decode_forecast(observation, tariff)[0]
    dt = DECISION_SECONDS / plant.substeps
    one_step = 1. - dt * plant.conductance / plant.capacity
    retention = one_step ** plant.substeps
    response = dt / plant.capacity * sum(one_step ** step for step in range(plant.substeps))
    passive = retention * measured + (1. - retention) * ambient + response * load
    power = (np.array([plant.lower + margin, plant.upper - margin]) - passive) / response
    actions = power / np.where(power >= 0., max(plant.heat_w, 1.), max(plant.cool_w, 1.))
    physical = (plant.limit(-1., previous), plant.limit(1., previous))
    low, high = np.clip(actions, *physical)
    return float(np.clip(proposed, low, high))


class ControlledTariffEnv(TariffEnvV3):
    def __init__(self, *args, residual=None, residual_limit=.25, project_action=False,
                 comfort_weight=None, **kwargs):
        super().__init__(*args, **kwargs)
        if residual not in (None, "feedforward_pid", "nominal_mpc"):
            raise ValueError("Unknown residual baseline.")
        if (residual or project_action) and not self.visible_forecast:
            raise ValueError("Residual control and projection require forecast features.")
        if not 0. < residual_limit <= 1. or (comfort_weight is not None and comfort_weight < 0.):
            raise ValueError("Use a positive residual bound and a nonnegative comfort weight.")
        self.residual = residual
        self.baseline = None
        if residual == "feedforward_pid":
            self.baseline = FeedForwardPID(self.nominal, self.tariff)
        if residual == "nominal_mpc":
            self.baseline = ThermalMPC(self.nominal, self.tariff, horizon=self.visible_forecast)
        self.residual_limit = residual_limit
        self.project_action = project_action
        self.comfort_weight = comfort_weight
        self.base_length = BASE_FEATURES + self.visible_forecast * FORECAST_WIDTH
        self.baseline_action = 0.

        self.baseline_index = None
        if self.baseline is not None:
            self.feature_names.append("residual_baseline_command")
            self.observation_space = gym.spaces.Box(-1e12, 1e12, (len(self.feature_names),), np.float32)

    def observe(self):
        features = super().observe()
        if self.baseline is None:
            return features
        if self.baseline_index != self.index:
            self.baseline_action = self.baseline(features[:self.base_length])
            self.baseline_index = self.index
        return np.append(features, np.float32(self.baseline_action))

    def reset(self, *, seed=None, options=None):
        if self.baseline is not None:
            self.baseline.reset()
        self.baseline_index = None
        return super().reset(seed=seed, options=options)

    def set_comfort_weight(self, weight):
        self.comfort_weight = float(weight)

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError("Expected one finite action.")
        policy_action = float(np.clip(action[0], -1., 1.))
        observation = self.observe()[:self.base_length]
        combined = policy_action
        baseline_action = None
        if self.baseline is not None:
            baseline_action = self.baseline_action
            combined = float(np.clip(baseline_action + self.residual_limit * policy_action, -1., 1.))
        projected = nominal_projection(self.nominal, observation, self.tariff, combined) if self.project_action else combined
        observation, reward, terminated, truncated, info = super().step(np.array([projected], dtype=np.float32))
        if self.comfort_weight is not None:
            comfort = -self.comfort_weight * info["outside_s"] / 3600.
            reward += comfort - info["reward_comfort"]
            info.update(reward_comfort=comfort, reward=reward, comfort_weight=self.comfort_weight)
        info.update(policy_action=policy_action, baseline_action=baseline_action,
                    action_before_projection=combined, projected_action=projected,
                    projection_active=abs(projected - combined) > 1e-8)
        return observation, reward, terminated, truncated, info
def tariff_environment(*args, **options):
    control_options = {"residual", "residual_limit", "project_action", "comfort_weight"}
    cls = ControlledTariffEnv if options.keys() & control_options else TariffEnvV3
    return cls(*args, **options)
