"""Shared-information feedback and receding-horizon baselines for the tariff task."""
from dataclasses import dataclass, field

import numpy as np

from environment.plant import DECISION_SECONDS
from environment.tariff import decode_forecast

from . import PID


def feedback_view(observation, target):
    values = np.zeros(11)
    values[[0, 3, 4, 10]] = (22 + observation[0] * 10, observation[1], target, observation[2])
    return values


@dataclass
class TariffFeedback:
    controller: object
    target: float

    def reset(self):
        self.controller.reset()

    def __call__(self, observation):
        return self.controller(feedback_view(observation, self.target))


@dataclass
class FeedForwardPID:
    plant: object
    tariff: object
    gain: float = 1.
    pid: PID = field(default_factory=lambda: PID(kp=.55, ki=.5, kd=0.))

    def reset(self):
        self.pid.reset()

    def __call__(self, observation):
        room = 22 + observation[0] * 10
        _, ambient, load = decode_forecast(observation, self.tariff)[0]
        required = -(self.plant.conductance * (ambient - room) + load)
        capacity = self.plant.heat_w if required >= 0 else self.plant.cool_w
        feedback = self.pid(feedback_view(observation, self.plant.target))
        offset = required / capacity if capacity else 0.
        return float(np.clip(feedback + self.gain * offset, -1, 1))


@dataclass
class ThermalMPC:
    """Two-hour beam search over feasible commands and a nominal linear plant."""

    plant: object
    tariff: object
    horizon: int = 24
    beam_size: int = 24
    margin: float = .15

    def reset(self):
        pass

    def __call__(self, observation):
        plant = self.plant
        lead = decode_forecast(observation, self.tariff)
        current = np.array([[observation[5] * self.tariff.price_scale, lead[0, 1], lead[0, 2]]])
        forecast = np.vstack((current, lead))[:self.horizon]
        temperature = np.array([22 + observation[0] * 10])
        previous = np.array([observation[1]])
        costs = np.zeros(1)
        breach = np.zeros(1)
        first = np.zeros(1)
        dt = DECISION_SECONDS / plant.substeps
        retention = (1 - dt * plant.conductance / plant.capacity) ** plant.substeps
        response = (1 - retention) / plant.conductance if plant.conductance else DECISION_SECONDS / plant.capacity
        low, high = plant.lower + self.margin, plant.upper - self.margin
        minimum, maximum = -float(plant.cool_w > 0), float(plant.heat_w > 0)
        grid = np.linspace(minimum, maximum, 9)
        for step, (price, ambient, load) in enumerate(forecast):
            passive = retention * temperature + (1 - retention) * ambient + response * load
            needs = (np.array([low, plant.target, high]) - passive[:, None]) / response
            exact = np.divide(needs, np.where(needs >= 0, max(1., plant.heat_w), max(1., plant.cool_w)))
            actions = np.concatenate((np.broadcast_to(grid, (len(previous), len(grid))), exact), axis=1)
            actions = np.clip(actions, np.maximum(minimum, previous - plant.ramp)[:, None],
                              np.minimum(maximum, previous + plant.ramp)[:, None])
            delivered = actions * np.where(actions >= 0, plant.heat_w, plant.cool_w)
            predicted = passive[:, None] + response * delivered
            outside = np.maximum(low - predicted, 0) + np.maximum(predicted - high, 0)
            electric = np.where(delivered >= 0, delivered / plant.efficiency, -delivered / plant.cop)
            new_cost = costs[:, None] + price * electric * DECISION_SECONDS / 3_600_000
            new_cost += self.tariff.smoothness * abs(actions - previous[:, None])
            new_breach = breach[:, None] + outside
            order = np.lexsort((new_cost.ravel(), new_breach.ravel()))
            temperature_bins = np.round(predicted.ravel()[order] * 10).astype(int)
            action_bins = np.round(actions.ravel()[order] * 20).astype(int) + 20
            # The 41 action bins form a unique scalar key within each temperature bin.
            _, unique = np.unique(temperature_bins * 41 + action_bins, return_index=True)
            selected = order[np.sort(unique)[:self.beam_size]]
            first = actions.ravel()[selected] if step == 0 else first[selected // actions.shape[1]]
            temperature, previous = predicted.ravel()[selected], actions.ravel()[selected]
            costs, breach = new_cost.ravel()[selected], new_breach.ravel()[selected]
        return float(first[0])
