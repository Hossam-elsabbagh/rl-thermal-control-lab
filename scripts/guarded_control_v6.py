"""Causal feedback around a V6 tariff actor, with anti-windup and fault handling."""

from dataclasses import dataclass

import numpy as np
import torch

from pure_v6.observation import WIDTH


@dataclass(frozen=True)
class GuardConfig:
    kp: float
    ki: float
    authority: float
    edge: float
    setback: float = 0.0
    recovery: float = 0.0
    tracking: bool = False


class GuardedActor:
    def __init__(self, actor, horizon, config):
        self.actor = actor
        self.width = WIDTH + 2 * horizon
        self.config = config
        self.integral = None

    @torch.no_grad()
    def __call__(self, observation):
        requested = self.actor(observation)
        frame = observation.numpy()[:, -self.width:]
        error = 5.0 * frame[:, 0]
        valid = frame[:, 1].astype(bool)
        applied = frame[:, 2]
        trend = 2.0 * frame[:, 10]
        age = frame[:, 11] * 12.0
        config = self.config
        if self.integral is None:
            self.integral = np.zeros_like(error)
            self.previous = np.zeros_like(error)

        if config.tracking:
            return self.track(requested, frame, error, valid, applied, trend)

        # Relax toward the passive thermal direction when cooling or heating dominates.
        outdoor_error = 20.0 * frame[:, 5] - 10.0 * frame[:, 4]
        direction = np.clip((-self.integral + 0.04 * outdoor_error) / 0.30, -1, 1)
        offset = config.setback * direction
        tracking_error = offset - error
        edge_weight = np.clip((np.abs(error + 0.5 * trend) - config.edge) /
                              (2.0 - config.edge), 0, 1)
        # Restore center tracking when nearing the edge. Limit arbitrary RL input
        # to the remaining authority and track the action actually applied.
        tracking_error -= edge_weight * offset
        residual = config.authority * (1 - edge_weight) * requested.numpy()
        candidate = self.integral + config.ki * tracking_error / 12.0
        output = config.kp * tracking_error + candidate + residual
        saturated = (np.abs(output) > 1) & (output * tracking_error > 0)
        lagging = (self.previous - applied) * tracking_error > 0.001
        self.integral = np.where(valid & ~saturated & ~lagging,
                                 np.clip(candidate, -1, 1), self.integral)
        action = np.clip(config.kp * tracking_error + self.integral + residual, -1, 1)
        # Hold briefly across short dropouts, then use the learned steady effort.
        # Hardware-specific fault handling remains outside this simulator.
        fault_action = np.where(age <= 2, applied, self.integral)
        self.previous = np.where(valid, action, fault_action)
        return torch.as_tensor(self.previous, dtype=requested.dtype)

    def track(self, requested, frame, error, valid, applied, trend):
        config = self.config
        # Reduce economic authority before a predicted excursion. The trend
        # comes from consecutive indoor readings, including actuator lag.
        risk = np.maximum(np.abs(error), np.abs(error + 2 * trend))
        reserve = np.clip((1.55 - risk) / (1.55 - config.edge), 0, 1)
        offset = config.setback * np.clip(-self.integral / 0.20, -1, 1)
        tracking_error = reserve * offset - error
        residual = reserve * config.authority * (requested.numpy() - self.integral)
        recovery = -config.recovery * np.sign(error) * np.maximum(risk - 1.25, 0)
        proportional = config.kp * tracking_error + recovery
        candidate = self.integral + config.ki * tracking_error / 12
        effort = proportional + candidate + residual
        saturated = (np.abs(effort) > 1) & (effort * tracking_error > 0)
        blocked = (self.previous - applied) * tracking_error > 0.001
        self.integral = np.where(valid & ~saturated & ~blocked,
                                 np.clip(candidate, -1, 1), self.integral)
        action = np.clip(proportional + self.integral + residual, -1, 1)
        self.previous = np.where(valid, action, self.previous)
        return torch.as_tensor(self.previous, dtype=requested.dtype)
