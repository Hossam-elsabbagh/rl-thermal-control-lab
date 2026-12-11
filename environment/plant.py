from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Plant:
    capacity: float = 1_800_000
    conductance: float = 220
    heat_w: float = 5500
    cool_w: float = 6200
    efficiency: float = .98
    cop: float = 3.2
    ramp: float = .65
    target: float = 22
    lower: float = 20
    upper: float = 24
    cat_low: float = 10
    cat_high: float = 38
    substeps: int = 6

    def __post_init__(self):
        if not all(isfinite(value) for value in vars(self).values()):
            raise ValueError("Plant parameters must be finite.")
        if not self.cat_low < self.lower < self.target < self.upper < self.cat_high:
            raise ValueError("Require catastrophic low < minimum < target < maximum < catastrophic high.")
        if not 0 < self.efficiency <= 1 or min(self.capacity, self.cop) <= 0:
            raise ValueError("Require positive capacity and COP, and heating efficiency in (0, 1].")
        if min(self.heat_w, self.cool_w, self.conductance) < 0 or max(self.heat_w, self.cool_w) == 0:
            raise ValueError("Require nonnegative conductance and at least one enabled mode.")
        if not 0 < self.ramp <= 2 or not isinstance(self.substeps, int) or self.substeps < 1:
            raise ValueError("Require a ramp in (0, 2] and a positive integer integration count.")
        if DECISION_SECONDS / self.substeps * self.conductance / self.capacity > 1:
            raise ValueError("Increase substeps for monotone explicit Euler integration.")

    def thermal_w(self, command):
        return command * (self.heat_w if command >= 0 else self.cool_w)

    def electrical_w(self, thermal_w):
        return thermal_w / self.efficiency if thermal_w >= 0 else -thermal_w / self.cop

    @property
    def maximum_energy(self):
        return kwh(max(self.heat_w / self.efficiency, self.cool_w / self.cop), DECISION_SECONDS)

    def advance(self, temperature, ambient, thermal_w, load, dt):
        return temperature + dt / self.capacity * (
            self.conductance * (ambient - temperature) + thermal_w + load
        )

    def limit(self, request, previous):
        low = max(-1.0 if self.cool_w else 0.0, previous - self.ramp)
        high = min(1.0 if self.heat_w else 0.0, previous + self.ramp)
        return min(high, max(low, request))


DECISION_SECONDS = 300
HORIZON = 288


def kwh(power, seconds):
    return power * seconds / 3_600_000


def deviation(temperature, plant):
    return max(plant.lower - temperature, temperature - plant.upper, 0.0)


def band_interval(start, end, lower, upper, duration):
    """Entry and exit times along a linear segment, possibly an empty interval."""
    if start == end:
        return (0., duration) if lower <= start <= upper else (duration, 0.)
    first, last = sorted(((lower - start) / (end - start), (upper - start) / (end - start)))
    return max(0., first) * duration, min(1., last) * duration
