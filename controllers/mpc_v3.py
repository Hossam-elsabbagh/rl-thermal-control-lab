"""Model-predictive baselines that use nominal equipment and causal identification."""
from dataclasses import replace

import numpy as np

from controllers.tariff import ThermalMPC
from environment.scenarios import default_plant
from environment.tariff import BASE_FEATURES, FORECAST_WIDTH


class AdaptiveMPC:
    """Re-estimate envelope and response from observed transitions, with physical bounds."""

    def __init__(self, tariff, *, margin=.25, horizon=24):
        self.nominal = default_plant()
        self.controller = ThermalMPC(self.nominal, tariff, horizon=horizon, margin=margin)
        self.forecast_size = BASE_FEATURES + 24 * FORECAST_WIDTH
        self.minimum_updates = np.log1p(12.) / np.log(289.)

    def reset(self):
        self.controller.plant = self.nominal
        self.controller.reset()

    def __call__(self, observation):
        if len(observation) != self.forecast_size + 3:
            raise ValueError("Adaptive MPC requires a 24-step forecast and three identification features.")
        response, envelope, support = observation[-3:]
        if support >= self.minimum_updates:
            ratio = float(np.clip(1. + response, .45, 2.8))
            effective_conductance = float(np.clip((1. + envelope) / ratio, .4, 2.))
            self.controller.plant = replace(self.nominal, capacity=self.nominal.capacity / ratio,
                                            conductance=self.nominal.conductance * effective_conductance)
        return self.controller(observation[:self.forecast_size])