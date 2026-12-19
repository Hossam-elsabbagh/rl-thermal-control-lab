"""Causal comfort protection for the V6 tariff recovery controller."""

from dataclasses import dataclass

import numpy as np
import torch

from pure_v6.observation import WIDTH
from scripts.recovery_control_v6 import RecoveryActor, RecoveryConfig


@dataclass(frozen=True)
class ComfortConfig:
    setback: float = .32
    lead: float = 2.0
    correction: float = .38
    boundary: float = 1.15
    model_mix: float = .30
    fault_mix: float = .55
    filter_weight: float = .30
    residual: float = .06


class ComfortActor(RecoveryActor):
    def __init__(self, actor, horizon, config):
        super().__init__(actor, horizon, RecoveryConfig(config.setback))
        self.control = config

    def reset(self, error, ambient):
        super().reset(error, ambient)
        self.filtered = error.copy()
        self.filtered_trend = np.zeros_like(error)
        self.last_valid_effort = np.zeros_like(error)

    @torch.no_grad()
    def __call__(self, observations):
        frame = observations.numpy()[:, -self.width:]
        observed, valid = 5. * frame[:, 0], frame[:, 1].astype(bool)
        applied = frame[:, 2]
        ambient = 20. * frame[:, 5] - 10. * frame[:, 4]
        if self.room is None:
            self.reset(observed, ambient)
        room, trend, usable = self.estimate(observed, valid, applied, ambient)
        config = self.control
        # Smooth ordinary sensor noise. Preserve rapid measured excursions.
        weight = np.where(np.abs(trend) > .30, .1, config.filter_weight)
        smoothed = weight * self.filtered + (1. - weight) * room
        self.filtered = np.where(usable, smoothed, room)
        self.filtered_trend = .40 * self.filtered_trend + .60 * trend

        conductance, heat_gain, cool_gain, load_bias = self.model.T
        drift = conductance * (ambient - self.filtered) + load_bias
        gain = np.where(applied >= 0, heat_gain, cool_gain)
        model_trend = np.clip(drift + gain * applied, -1.2, 1.2)
        lead = config.lead * ((1. - config.model_mix) * self.filtered_trend
                             + config.model_mix * model_trend)
        projected = self.filtered + lead
        risk = np.maximum(np.abs(self.filtered), np.abs(projected))
        headroom = np.clip((1.60 - risk) / 1.15, 0., 1.)
        passive_direction = np.clip(-self.integral / .22, -1., 1.)
        price_boost = 0.
        if self.horizon:
            current = frame[:, 9]
            issued = frame[:, WIDTH + 1::2]
            price_boost = np.clip((current - issued.mean(axis=1)) * 1.8, -.25, .35)
        offset = headroom * config.setback * passive_direction * (1. + price_boost)
        error = offset - self.filtered
        requested = self.actor(observations).numpy()
        residual = config.residual * headroom * (requested - self.integral)
        reserve = -config.correction * np.sign(projected) * np.maximum(np.abs(projected) - config.boundary, 0.)
        proportional = .35 * error + reserve
        update = self.integral + .5 * error / 12.
        effort = proportional + update + residual
        capped = (np.abs(effort) > 1.) & (effort * error > 0.)
        limited = (self.last - applied) * error > .001
        self.integral = np.where(usable & ~capped & ~limited, np.clip(update, -1., 1.), self.integral)
        command = np.clip(proportional + self.integral + residual, -1., 1.)
        # Use the last steady effort as well as the learned passive response.
        # Reduce dependence on a single stale command as the outage persists.
        balance = np.clip(-drift / np.where(drift <= 0., heat_gain, cool_gain), -1., 1.)
        mix = config.fault_mix * np.minimum(self.missing / 4., 1.)
        steady = (1. - mix) * (.6 * self.integral + .4 * self.last_valid_effort) + mix * balance
        fallback = np.clip(steady - .30 * room + reserve, -1., 1.)
        self.last_valid_effort = np.where(usable, applied, self.last_valid_effort)
        emergency = usable & (np.abs(room) > 2.4) & (room * trend >= .15)
        command = np.where(emergency, -np.sign(room), command)
        self.last = np.where(usable, command, fallback)
        return torch.as_tensor(self.last, dtype=observations.dtype)
