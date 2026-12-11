from dataclasses import dataclass

import numpy as np

from environment.plant import DECISION_SECONDS


@dataclass
class Thermostat:
    on: float = .8
    off: float = .2
    power: float = 1.
    mode: int = 0

    def reset(self):
        self.mode = 0

    def __call__(self, observation):
        error = float(observation[4] - observation[0])
        if self.mode == 1 and error <= self.off or self.mode == -1 and error >= -self.off:
            self.mode = 0
        if self.mode == 0:
            self.mode = 1 if error >= self.on else -1 if error <= -self.on else 0
        return self.mode * self.power


@dataclass
class PID:
    kp: float = .5
    ki: float = .14
    kd: float = .03
    filter_time_h: float = .15
    integral: float = 0.
    derivative: float = 0.
    previous: float | None = None
    last_requested: float = 0.

    def reset(self):
        self.integral = self.derivative = self.last_requested = 0.
        self.previous = None

    def __call__(self, observation):
        dt = DECISION_SECONDS / 3600
        error = float(observation[4] - observation[0])
        actual = float(observation[3])
        if not observation[10]:
            self.previous = None
            self.derivative = 0.
            return self.last_requested
        raw = 0. if self.previous is None else (error - self.previous) / dt
        self.derivative += dt / (dt + self.filter_time_h) * (raw - self.derivative)
        self.previous = error
        candidate = self.integral + self.ki * error * dt
        output = self.kp * error + candidate + self.kd * self.derivative
        limited_in_error_direction = (self.last_requested - actual) * error > .001
        if not (abs(output) > 1 and output * error > 0 or limited_in_error_direction):
            self.integral = candidate
        output = self.kp * error + self.integral + self.kd * self.derivative
        self.last_requested = min(1., max(-1., output))
        return self.last_requested

