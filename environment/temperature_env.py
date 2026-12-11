from dataclasses import dataclass, replace
from math import cos, isfinite, pi, sin

import gymnasium as gym
import numpy as np

from .plant import DECISION_SECONDS, HORIZON, band_interval, deviation, kwh
from .scenarios import generate
from .tariff import BASE_FEATURES, FORECAST_WIDTH, TARIFF_OBSERVATION, forecast_table, load_tariff


SAFE_BAND = (20.0, 24.0)
GOAL_BAND = (21.8, 22.2)
GOAL_TARGET = 22.0
GOAL_SECONDS = 15 * 60
SAFE_REWARD = 1.0
UNSAFE_REWARD = -5.0
GOAL_REWARD = 10.0
GOAL_VARIANT = "goal_reward"


@dataclass(frozen=True)
class GoalSettings:
    safe_band: tuple[float, float] = SAFE_BAND
    goal_band: tuple[float, float] = GOAL_BAND
    hold_seconds: float = GOAL_SECONDS
    reward_mode: str = "legacy"
    potential_scale: float = 0.
    potential_gamma: float = .99

    def __post_init__(self):
        if self.reward_mode not in ("legacy", "terminal_bonus", "time_penalty"):
            raise ValueError("Unknown goal reward mode.")
        if not isfinite(self.potential_scale) or self.potential_scale < 0 or not 0 <= self.potential_gamma <= 1:
            raise ValueError("Use finite nonnegative shaping scale and discount between zero and one.")
        low, high = self.safe_band
        goal_low, goal_high = self.goal_band
        if not all(isfinite(x) for x in (low, high, goal_low, goal_high, self.hold_seconds)):
            raise ValueError("Temperature bands and hold duration must be finite.")
        if not low <= goal_low < goal_high <= high:
            raise ValueError("The goal band must have positive width and be contained in the safe band.")
        if not 0 < self.hold_seconds <= HORIZON * DECISION_SECONDS:
            raise ValueError("Choose a hold duration greater than zero and at most 24 hours.")

    @property
    def target(self):
        return (self.goal_band[0] + self.goal_band[1]) / 2


DEFAULT_GOAL = GoalSettings()
FIXED_GOAL_VARIANT = "goal_reward_fixed"
FIXED_GOAL = GoalSettings(reward_mode="time_penalty")
SHAPED_GOAL_VARIANT = "goal_reward_shaped"
SHAPED_GOAL = replace(FIXED_GOAL, potential_scale=2.)


def goal_reward_terms(settings, decision, safe, won):
    """Calculate the reward for a one-based decision index."""
    safe_reward = -.01 if settings.reward_mode == "time_penalty" else SAFE_REWARD
    bonus = SAFE_REWARD * (HORIZON - decision) if settings.reward_mode == "terminal_bonus" else 0.
    return {
        "reward_safe": safe_reward if safe and not won else 0.,
        "reward_tracking": 0., "reward_energy": 0., "reward_variation": 0.,
        "reward_unsafe": 0. if safe or won else UNSAFE_REWARD,
        "reward_goal": GOAL_REWARD + bonus if won else 0.,
    }


def goal_hold(start, end, duration, held, settings=DEFAULT_GOAL):
    lower, upper = settings.goal_band
    required = settings.hold_seconds
    entry, exit = band_interval(start, end, lower, upper, duration)
    prefix = held if lower <= start <= upper else 0.
    available = exit - entry
    if available >= 0 and prefix + available >= required - 1e-9:
        return required, max(0., min(exit, entry + required - prefix)), True
    return (prefix + max(0., available) if lower <= end <= upper else 0.), duration, False


@dataclass(frozen=True)
class RewardWeights:
    safe: float = 1
    tracking: float = 4
    energy: float = .5
    variation: float = .1
    unsafe: float = 20


def reward_terms(plant, weights, temperature, energy, applied, previous, safe):
    error = (temperature - plant.target) / ((plant.upper - plant.lower) / 2)
    return {
        "reward_safe": weights.safe if safe else 0.0,
        "reward_tracking": -weights.tracking * error ** 2,
        "reward_energy": -weights.energy * energy / plant.maximum_energy,
        "reward_variation": -weights.variation * abs(applied - previous),
        "reward_unsafe": 0.0 if safe else -weights.unsafe,
    }


def fallback(plant, measured, valid):
    if not valid:
        return 0.0, "invalid_sensor"
    if measured < plant.lower or measured > plant.upper:
        return min(1., max(-1., .9 * (plant.target - measured))), "measured_band_breach"
    return None, ""


class TemperatureEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, scenarios=None, supervise=True, weights=None, render_mode=None, *, goal=DEFAULT_GOAL, task=None,
                 tariff=None, forecast_steps=12, observation_spec=None):
        self.scenarios = tuple(scenarios or ())
        self.supervise = supervise
        # Calls without a task retain the archived weight-based API.
        self.task = ("goal" if weights is None else "study") if task is None else task
        if self.task not in ("goal", "study", "tariff"):
            raise ValueError(f"Unknown temperature task: {self.task}")
        if self.task == "goal" and weights is not None:
            raise ValueError("Weighted rewards are only available in study and tariff tasks.")
        self.weights = None if self.task == "goal" else weights or RewardWeights()
        self.goal_task = self.task == "goal"
        self.goal = goal
        self.render_mode = render_mode
        self.action_space = gym.spaces.Box(-1., 1., (1,), np.float32)
        self.tariff = (tariff or load_tariff()) if self.task == "tariff" else None
        self.forecast_steps = forecast_steps
        if observation_spec is None:
            observation_spec = (TARIFF_OBSERVATION if self.tariff else
                                "legacy_goal" if self.goal_task else "legacy_study")
        allowed = ("legacy_study", TARIFF_OBSERVATION) if self.tariff else (
            ("legacy_goal",) if self.goal_task else ("legacy_study",))
        if observation_spec not in allowed:
            raise ValueError(f"Unsupported observation spec for {self.task}: {observation_spec}")
        self.observation_spec = observation_spec
        if self.tariff and forecast_steps not in (12, 24):
            raise ValueError("A forecast must contain 12 or 24 decisions.")
        size = BASE_FEATURES + FORECAST_WIDTH * forecast_steps if observation_spec == TARIFF_OBSERVATION else (
            18 if self.goal_task else 17)
        self.observation_space = gym.spaces.Box(-1e12, 1e12, (size,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "scenario" in options:
            self.scenario = options["scenario"]
        elif self.scenarios:
            self.scenario = self.scenarios[int(self.np_random.integers(len(self.scenarios)))]
        else:
            self.scenario = generate(int(self.np_random.integers(10_000, 10_128)))
        self.plant = self.scenario.plant
        if self.goal_task:
            self.plant = replace(self.plant, target=self.goal.target, lower=self.goal.safe_band[0],
                                 upper=self.goal.safe_band[1])
        self.goal_seconds = 0.
        self.temperature = self.scenario.initial
        self.last_good = self.plant.target
        self.index = 0
        self.applied = 0.
        self.energy = 0.
        self.elapsed = 0.
        self.done = False
        if self.observation_spec == TARIFF_OBSERVATION:
            self.forecasts = forecast_table(self.scenario, self.tariff, self.forecast_steps)
        return self.observe(), {"scenario": self.scenario.identifier}

    def observe(self):
        s, p, i = self.scenario, self.plant, self.index
        measure = self.temperature + s.noise[i]
        self.sensor_valid = not s.missing[i] and isfinite(measure) and -50 <= measure <= 80
        if self.sensor_valid:
            self.last_good = measure
        angle = 2 * pi * i / HORIZON
        observation = [
            self.last_good, s.ambient[i], s.load[i], self.applied,
            p.target, p.lower, p.upper, sin(angle), cos(angle), i / HORIZON,
            self.sensor_valid, p.capacity / 1e6, p.conductance, p.heat_w,
            p.cool_w, p.efficiency / p.cop, p.ramp,
        ]
        if self.observation_spec == TARIFF_OBSERVATION:
            features = [(self.last_good - 22.) / 10., self.applied, self.sensor_valid,
                        sin(angle), cos(angle), self.tariff.price(i) / self.tariff.price_scale]
            return np.concatenate((np.array(features, dtype=np.float32), self.forecasts[i]))
        if self.goal_task:
            observation.append(self.goal_seconds / self.goal.hold_seconds)
        return np.array(observation, dtype=np.float32)

    def forcings(self, index, substep):
        return self.scenario.ambient[index], self.scenario.load[index]

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before stepping a completed episode.")
        action = np.asarray(action)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError("Expected one finite action.")
        requested = float(action[0])
        previous = self.applied
        applied = self.plant.limit(requested, previous)
        reason = ""
        if self.supervise:
            override, reason = fallback(self.plant, self.last_good, self.sensor_valid)
            if override is not None:
                applied = self.plant.limit(override, previous)
        self.applied = applied
        p, s, i = self.plant, self.scenario, self.index
        valid = self.sensor_valid
        measured = self.last_good
        q = p.thermal_w(applied)
        power = p.electrical_w(q)
        dt = DECISION_SECONDS / p.substeps
        start = self.temperature
        samples = [start]
        catastrophic = not p.cat_low < start < p.cat_high
        won = False
        duration = outside = envelope_j = internal_j = 0.
        if not catastrophic:
            for j in range(p.substeps):
                ambient, load = self.forcings(i, j)
                before = self.temperature
                proposed = p.advance(before, ambient, q, load, dt)
                used = dt
                catastrophic = not p.cat_low < proposed < p.cat_high
                if self.goal_task or self.tariff:
                    if catastrophic:
                        boundary = p.cat_low if proposed <= p.cat_low else p.cat_high
                        used = dt * (boundary - before) / (proposed - before)
                        proposed = boundary
                    if self.goal_task:
                        self.goal_seconds, used, won = goal_hold(before, proposed, used, self.goal_seconds, self.goal)
                    if won:
                        proposed = p.advance(before, ambient, q, load, used)
                    entry, exit = band_interval(before, proposed, p.lower, p.upper, used)
                    outside += used - max(0., exit - entry)
                envelope_j += p.conductance * (ambient - before) * used
                internal_j += load * used
                self.temperature = proposed
                samples.append(proposed)
                duration += used
                if catastrophic or won:
                    break
        if self.task == "study":
            duration = (len(samples) - 1) * dt
            outside = sum(deviation(temp, p) > 0 for temp in samples[1:]) * dt
        severity = max(deviation(temp, p) for temp in samples)
        interval_energy = kwh(power, duration)
        self.energy += interval_energy
        self.elapsed += duration
        safe = severity == 0
        if self.goal_task:
            terms = goal_reward_terms(self.goal, i + 1, safe, won)
            if self.goal.potential_scale:
                scale = self.goal.potential_scale / (p.upper - p.lower)
                current = -scale * abs(start - p.target)
                finished = catastrophic or won or i + 1 == HORIZON
                future = 0. if finished else -scale * abs(self.temperature - p.target)
                terms["reward_potential"] = self.goal.potential_gamma * future - current
        elif self.tariff:
            price = self.tariff.price(i)
            cost = price * interval_energy
            terms = {
                "reward_cost": -cost,
                "reward_comfort": -self.tariff.comfort_per_hour * outside / 3600,
                "reward_variation": -self.tariff.smoothness * abs(applied - previous),
                "reward_emergency": -self.tariff.emergency_penalty if catastrophic else 0.,
            }
        else:
            terms = reward_terms(p, self.weights, self.temperature, interval_energy, applied, previous, safe)
        self.index += 1
        terminated = catastrophic or won
        truncated = self.index == HORIZON and not terminated
        self.done = terminated or truncated
        reward = sum(terms.values())
        info = {
            "step": self.index, "seconds": self.elapsed, "duration_s": duration,
            "temperature": self.temperature, "start_temperature": start, "measured_temperature": measured,
            "sensor_valid": valid, "ambient": s.ambient[i], "load_w": s.load[i], "target": p.target,
            "lower": p.lower, "upper": p.upper, "requested": requested, "applied": applied,
            "thermal_w": q, "electrical_w": power if duration else 0., "energy_kwh": interval_energy,
            "envelope_j": envelope_j, "internal_j": internal_j, "hvac_j": q * duration,
            "stored_j": p.capacity * (self.temperature - start),
            "cumulative_kwh": self.energy, "max_interval_kwh": p.maximum_energy,
            "outside_s": outside, "severity": severity, "violation": severity > 0,
            "actuator_limited": p.limit(requested, previous) != requested,
            "safety_override": bool(reason), "override_reason": reason,
            "terminated": terminated, "truncated": truncated,
            "end_reason": "catastrophic" if catastrophic else "goal" if won else "horizon" if truncated else "",
            "reward": reward, **terms,
        }
        if self.tariff:
            info.update(price=price, electricity_cost=cost)
        if self.goal_task:
            info.update(goal_hold_s=self.goal_seconds, goal_reached=won,
                        goal_lower=self.goal.goal_band[0], goal_upper=self.goal.goal_band[1],
                        goal_required_s=self.goal.hold_seconds, goal_reward_mode=self.goal.reward_mode)
        return self.observe(), reward, terminated, truncated, info

    def render(self):
        return f"{self.elapsed / 3600:.2f} h | {self.temperature:.2f} °C | {self.energy:.3f} kWh"

    def close(self):
        pass

