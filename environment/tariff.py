"""Time-of-use tariffs and fixed-scale observations shared by tariff controllers."""
import json
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .plant import DECISION_SECONDS, HORIZON
from .scenarios import ROOT

TARIFF_OBSERVATION = "tariff_forecast_v1"
FORECAST_WIDTH = 3
BASE_FEATURES = 6
AMBIENT_SCALE = 30.
LOAD_SCALE = 20_000.


@dataclass(frozen=True)
class Tariff:
    hourly_prices: tuple[float, ...]
    ambient_noise_c: float
    load_noise_w: float
    comfort_per_hour: float
    smoothness: float
    emergency_penalty: float

    def __post_init__(self):
        if len(self.hourly_prices) != 24 or not all(isfinite(p) and p > 0 for p in self.hourly_prices):
            raise ValueError("Specify 24 finite, positive hourly prices.")
        quantities = (self.ambient_noise_c, self.load_noise_w, self.comfort_per_hour,
                      self.smoothness, self.emergency_penalty)
        if not all(isfinite(x) and x >= 0 for x in quantities):
            raise ValueError("Forecast noise and penalties must be finite and nonnegative.")

    @property
    def price_scale(self):
        return max(self.hourly_prices)

    def price(self, decision):
        return self.hourly_prices[(decision * DECISION_SECONDS // 3600) % 24]


def load_tariff():
    settings = json.loads((ROOT / "config/tariff.json").read_text(encoding="utf-8"))
    return Tariff(**settings)


def forecast_table(scenario, tariff, count):
    """Construct reproducible forecasts for each issue time, with no lead-zero load."""
    if count not in (12, 24):
        raise ValueError("A forecast must contain 12 or 24 decisions.")
    issue = np.arange(HORIZON + 1)[:, None]
    ahead = issue + np.arange(1, count + 1)
    samples = np.minimum(ahead, HORIZON)
    random = np.random.default_rng(np.random.SeedSequence([scenario.seed, 541]))
    ambient = (np.asarray(scenario.ambient)[samples] +
               random.normal(0., tariff.ambient_noise_c, ahead.shape) - 20.) / AMBIENT_SCALE
    load = (np.asarray(scenario.load)[samples] +
            random.normal(0., tariff.load_noise_w, ahead.shape)) / LOAD_SCALE
    prices = np.asarray(tariff.hourly_prices)[ahead * DECISION_SECONDS // 3600 % 24] / tariff.price_scale
    return np.stack((prices, ambient, load), axis=-1).reshape(HORIZON + 1, -1).astype(np.float32)


def decode_forecast(observation, tariff):
    data = observation[BASE_FEATURES:].reshape(-1, FORECAST_WIDTH)
    return data * np.array([tariff.price_scale, AMBIENT_SCALE, LOAD_SCALE]) + np.array([0., 20., 0.])
