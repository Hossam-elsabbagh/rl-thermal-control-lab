"""Causal sensor recovery and limited economic control for the V6 tariff actor."""

from dataclasses import dataclass

import numpy as np
import torch

from pure_v6.observation import WIDTH


@dataclass(frozen=True)
class RecoveryConfig:
    setback: float
    recovery: float = .25
    residual: float = .08
    prediction: float = .8
    recenter: float = 2.4
    hold_only: bool = False


class RecoveryActor:
    def __init__(self, actor, horizon, config):
        self.actor = actor
        self.width = WIDTH + 2 * horizon
        self.horizon = horizon
        self.config = config
        self.room = None

    def reset(self, error, ambient):
        n = len(error)
        self.room = error.copy()
        self.outdoor = ambient.copy()
        self.observed = error.copy()
        self.flat = np.zeros(n, dtype=int)
        self.missing = self.flat.copy()
        self.integral = np.zeros(n)
        self.last = np.zeros(n)
        # Nominal five-minute response. Adapt using consecutive good readings.
        self.model = np.tile([.036, .88, 1.0, 0.0], (n, 1))
        self.covariance = np.broadcast_to(np.diag([.0006, .25, .25, .04]), (n, 4, 4)).copy()

    def estimate(self, measured, valid, action, ambient):
        features = np.column_stack((self.outdoor - self.room, np.maximum(action, 0),
                                    np.minimum(action, 0), np.ones(len(action))))
        delta = np.einsum("ij,ij->i", features, self.model)
        predicted = self.room + np.clip(delta, -2, 2)
        change = measured - self.observed
        flat = valid & (np.abs(change) <= .012)
        move = (np.abs(delta) >= .12) | (np.abs(action) >= .55)
        self.flat = np.where(flat, self.flat + 1, 0)
        usable = valid & ~((self.flat >= 3) & move)
        resumed = usable & (self.missing > 0)
        learn = usable & ~resumed & ~flat
        projection = np.einsum("ijk,ik->ij", self.covariance, features)
        gain = projection / (.992 + np.einsum("ij,ij->i", features, projection))[:, None]
        innovation = np.clip(measured - predicted, -.7, .7)
        updated = self.model + learn[:, None] * gain * innovation[:, None]
        self.model = np.clip(updated, [.002, .12, .12, -.8], [.22, 3.2, 3.2, .8])
        update = (self.covariance - gain[:, :, None] * projection[:, None, :]) / .992
        self.covariance = np.where(learn[:, None, None], update, self.covariance)
        self.missing = np.where(usable, 0, self.missing + 1)
        # Bound the open-loop prediction around the last reading as outages grow.
        radius = np.minimum(5., .35 + .45 * self.missing)
        substitute = np.clip(predicted, self.observed - radius, self.observed + radius)
        room = np.where(usable, measured, substitute)
        trend = np.where(resumed, 0., room - self.room)
        self.observed = np.where(usable, measured, self.observed)
        self.room, self.outdoor = room, ambient
        return room, trend, usable

    @torch.no_grad()
    def __call__(self, observations):
        frame = observations.numpy()[:, -self.width:]
        measured, valid = 5. * frame[:, 0], frame[:, 1].astype(bool)
        applied = frame[:, 2]
        ambient = 20. * frame[:, 5] - 10. * frame[:, 4]
        if self.room is None:
            self.reset(measured, ambient)
        room, trend, usable = self.estimate(measured, valid, applied, ambient)
        config = self.config
        risk = np.maximum(np.abs(room), np.abs(room + 2. * trend))
        headroom = np.clip((1.6 - risk) / 1.1, 0., 1.)
        direction = np.clip(-self.integral / .22, -1, 1)
        price = frame[:, 9]
        if self.horizon:
            future = frame[:, WIDTH + 1::2]
            # Ease tracking most when the current price exceeds near-term prices.
            price_boost = np.clip((price - future.mean(axis=1)) * 1.8, -.25, .35)
        else:
            price_boost = 0.
        offset = headroom * config.setback * direction * (1. + price_boost)
        error = np.where(usable, offset - room, -room)
        requested = self.actor(observations).numpy()
        residual = np.where(usable, config.residual * headroom * (requested - self.integral), 0.)
        # Correct fast outward motion early, while keeping the regular PI gains.
        projected = room + 1.5 * trend
        reserve = -config.recovery * np.sign(projected) * np.maximum(np.abs(projected) - 1.25, 0.)
        proportional = .35 * error + reserve
        update = self.integral + .5 * error / 12.
        effort = proportional + update + residual
        frozen = ((np.abs(effort) > 1.) & (effort * error > 0.)) | ((self.last - applied) * error > .001)
        self.integral = np.where(usable & ~frozen, np.clip(update, -1., 1.), self.integral)
        action = np.clip(proportional + self.integral + residual, -1., 1.)
        fallback = np.clip(self.integral - config.prediction * .35 * room + reserve, -1., 1.)
        if config.hold_only:
            fallback = self.last
        emergency = usable & (np.abs(room) > config.recenter) & (room * trend >= .15)
        action = np.where(emergency, -np.sign(room), action)
        self.last = np.where(usable, action, fallback)
        return torch.as_tensor(self.last, dtype=observations.dtype)
