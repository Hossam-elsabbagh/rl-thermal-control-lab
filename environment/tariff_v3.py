"""Causal tariff observations with optional memory and a diagnostic plant oracle."""
from collections import deque
from dataclasses import replace

import gymnasium as gym
import numpy as np

from environment.plant import DECISION_SECONDS
from environment.scenarios import default_plant
from environment.tariff import AMBIENT_SCALE, BASE_FEATURES, FORECAST_WIDTH, LOAD_SCALE
from environment.temperature_env import TemperatureEnv


PLANT_FEATURES = ("capacity", "conductance", "heat_w", "cool_w", "efficiency", "cop", "ramp")
BASE_NAMES = ("temperature", "last_action", "sensor_valid", "time_sin", "time_cos", "price")
HISTORY_NAMES = ("temperature", "action", "nominal_thermal_power", "observed")
ID_NAMES = ("effective_response", "effective_envelope", "valid_identification_updates")


class OnlineIdentification:
    """Estimate two effective temperature response coefficients from noisy observations."""

    def __init__(self, nominal, forgetting=.995):
        self.nominal = nominal
        self.forgetting = forgetting
        self.reset()

    def reset(self):
        # Estimated delta C = beta[0] * power / LOAD_SCALE + beta[1] * gap / AMBIENT_SCALE.
        self.reference = DECISION_SECONDS / self.nominal.capacity * np.array(
            [LOAD_SCALE, AMBIENT_SCALE * self.nominal.conductance])
        self.beta = self.reference.copy()
        self.covariance = np.diag([8., 8.])
        self.updates = 0

    def update(self, change, applied, ambient, load, start):
        thermal_power = self.nominal.thermal_w(applied)
        x = np.array([(thermal_power + load) / LOAD_SCALE, (ambient - start) / AMBIENT_SCALE])
        if x @ x < 1e-4:
            return
        product = self.covariance @ x
        gain = product / (self.forgetting + x @ product)
        self.beta += gain * (change - x @ self.beta)
        self.covariance = (self.covariance - np.outer(gain, product)) / self.forgetting
        self.covariance = .5 * (self.covariance + self.covariance.T)
        self.updates += 1

    def features(self):
        return [*(self.beta / self.reference - 1.), np.log1p(self.updates) / np.log(289.)]


class TariffEnvV3(TemperatureEnv):
    def __init__(self, scenarios=None, *, forecast_steps=24, history_steps=0, oracle=False,
                 identify=False, curriculum=False, supervise=False, tariff=None):
        if forecast_steps not in (0, 12, 24) or history_steps < 0 or identify and not forecast_steps:
            raise ValueError("Use 0, 12, or 24 forecast steps, and require forecasts for identification.")
        super().__init__(scenarios, task="tariff", tariff=tariff, supervise=supervise,
                         forecast_steps=forecast_steps or 12)
        self.visible_forecast = forecast_steps
        self.history_steps = history_steps
        self.oracle = oracle
        self.nominal = default_plant()
        self.estimator = OnlineIdentification(self.nominal) if identify else None
        self.curriculum = curriculum
        self.curriculum_progress = 0.
        self.history = deque(maxlen=history_steps)
        self.last_observation = None
        self.feature_names = list(BASE_NAMES)
        self.feature_names.extend(f"{feature}_lead_{lead}" for lead in range(1, forecast_steps + 1)
                                  for feature in ("price", "ambient", "load"))
        self.feature_names.extend(f"{feature}_lag_{lag}" for lag in range(1, history_steps + 1)
                                  for feature in HISTORY_NAMES)
        if history_steps:
            self.feature_names.append("observed_temperature_trend")
        if oracle:
            self.feature_names.extend(f"oracle_{field}" for field in PLANT_FEATURES)
        if identify:
            self.feature_names.extend(ID_NAMES)
        self.observation_space = gym.spaces.Box(-1e12, 1e12, (len(self.feature_names),), np.float32)

    def set_curriculum_progress(self, progress):
        self.curriculum_progress = float(np.clip(progress, 0., 1.))

    def reset(self, *, seed=None, options=None):
        self.history.clear()
        self.last_observation = None
        if self.estimator is not None:
            self.estimator.reset()
        if self.curriculum and self.scenarios and not options:
            if seed is not None:
                gym.Env.reset(self, seed=seed)
            case = self.scenarios[int(self.np_random.integers(len(self.scenarios)))]
            weight = .25 + .75 * self.curriculum_progress
            plant = replace(case.plant, **{
                name: getattr(self.nominal, name) + weight * (getattr(case.plant, name) - getattr(self.nominal, name))
                for name in PLANT_FEATURES
            })
            return super().reset(options={"scenario": replace(case, plant=plant)})
        return super().reset(seed=seed, options=options)

    def observe(self):
        raw = super().observe()
        visible = raw[:BASE_FEATURES + self.visible_forecast * FORECAST_WIDTH]
        previous = self.last_observation
        if previous is not None and previous[0] != self.index:
            _, temperature, valid, ambient, load = previous
            if self.estimator is not None and valid and self.sensor_valid:
                self.estimator.update(self.last_good - temperature, self.applied, ambient, load, temperature)
            if self.history_steps:
                self.history.appendleft(((temperature - 22.) / 10., self.applied,
                                         self.nominal.thermal_w(self.applied) / LOAD_SCALE, float(valid)))
        self.last_observation = (self.index, self.last_good, self.sensor_valid,
                                 raw[BASE_FEATURES + 1] * AMBIENT_SCALE + 20.,
                                 raw[BASE_FEATURES + 2] * LOAD_SCALE)
        extras = []
        if self.history_steps:
            for row in self.history:
                extras.extend(row)
            extras.extend([0.] * len(HISTORY_NAMES) * (self.history_steps - len(self.history)))
            before = self.history[0] if self.history else None
            current = visible[0]
            extras.append((current - before[0]) * 10. if self.sensor_valid and before and before[3] else 0.)
        if self.oracle:
            extras.extend(getattr(self.plant, field) / getattr(self.nominal, field) - 1 for field in PLANT_FEATURES)
        if self.estimator is not None:
            extras.extend(self.estimator.features())
        return np.concatenate((visible, np.asarray(extras, dtype=np.float32)))