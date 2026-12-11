import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .plant import HORIZON, Plant

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "train": (10000, 128), "validation": (20000, 8), "test": (30000, 16),
    "robustness": (40000, 30), "smoke": (50000, 4), "smoke_robustness": (60000, 10),
}
STRESSES = (
    "unseen_weather", "heat_pulse", "ambient_jump", "high_capacity",
    "low_capacity", "high_conductance", "sensor_noise", "sensor_dropout",
    "cold_start", "infeasible_load",
)


@dataclass(frozen=True)
class Scenario:
    seed: int
    kind: str
    plant: Plant
    initial: float
    ambient: list
    load: list
    noise: list
    missing: list

    @property
    def identifier(self):
        return f"{self.kind}-{self.seed}"


def default_plant():
    return Plant(**json.loads((ROOT / "config/default.json").read_text()))


def generate(seed, kind="nominal", plant=None, initial=None, noise_sd=None, extra_load=0, weather="Mixed"):
    rng = np.random.default_rng(seed)
    clock = np.arange(HORIZON + 1) / 12
    randomize_plant = plant is None
    plant = plant or default_plant()
    if randomize_plant:
        plant = replace(plant, capacity=plant.capacity * rng.uniform(.85, 1.15),
                        conductance=plant.conductance * rng.uniform(.85, 1.15))
    ambient_mean = rng.uniform(10, 33)
    ambient_mean = {"Cool": 12, "Mild": 22, "Hot": 32}.get(weather, ambient_mean)
    ambient = ambient_mean + rng.uniform(3, 7) * np.cos((clock - rng.uniform(13, 17)) * np.pi / 12)
    load = 100 + rng.uniform(300, 1100) * ((clock >= 8) & (clock < 19)) + extra_load
    initial = plant.target + rng.uniform(-1.2, 1.2) if initial is None else initial
    missing = np.zeros(len(clock), dtype=bool)
    if kind == "unseen_weather":
        ambient += 4 * np.sin(clock * np.pi / 3)
    elif kind == "heat_pulse":
        load[120:144] += 4200
    elif kind == "ambient_jump":
        ambient[120:] += 10
    elif kind == "high_capacity":
        plant = replace(plant, capacity=plant.capacity * 2)
    elif kind == "low_capacity":
        plant = replace(plant, capacity=plant.capacity * .4)
    elif kind == "high_conductance":
        plant = replace(plant, conductance=plant.conductance * 1.9)
    elif kind == "sensor_dropout":
        missing[120:156] = True
    elif kind == "cold_start":
        initial = plant.lower - 2
    elif kind == "infeasible_load":
        load[120:180] += 16000
    elif kind not in ("nominal", "sensor_noise"):
        raise ValueError(f"Unknown disturbance type {kind}")
    noise = rng.normal(0, noise_sd if noise_sd is not None else (.85 if kind == "sensor_noise" else .03), len(clock))
    return Scenario(seed, kind, plant, float(initial), ambient.tolist(), load.tolist(), noise.tolist(), missing.tolist())


def write_splits():
    for split, (start, count) in SPLITS.items():
        kinds = {"robustness": [kind for kind in STRESSES for _ in range(3)],
                 "smoke_robustness": STRESSES}.get(split, ["nominal"] * count)
        scenarios = [generate(start + i, kind) for i, kind in enumerate(kinds)]
        path = ROOT / "data" / split / "synthetic.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(item) for item in scenarios]), encoding="utf-8")


def read_split(split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split}")
    path = ROOT / "data" / split / "synthetic.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    return [Scenario(**(item | {"plant": Plant(**item["plant"])})) for item in items]

