"""Independent synthetic splits with broad plant and forcing randomization."""
import argparse
import json
from dataclasses import asdict, replace

import numpy as np

from .plant import HORIZON, Plant
from .scenarios import ROOT, STRESSES, Scenario, default_plant, generate

SPLITS_V2 = {"train_v2": (71_000, 128), "validation_v2": (72_000, 8),
             "test_v2": (73_000, 16), "test_ood": (74_000, 30)}
IN_DISTRIBUTION = {"capacity": (.6, 1.5), "conductance": (.65, 1.5),
                   "heat_w": (.7, 1.4), "cool_w": (.7, 1.4),
                   "efficiency": (.85, 1.), "cop": (2.1, 4.4), "ramp": (.3, 1.)}
OUT_OF_DISTRIBUTION = {"capacity": (.35, 2.2), "conductance": (.4, 1.9),
                       "heat_w": (.45, 1.8), "cool_w": (.45, 1.8),
                       "efficiency": (.7, 1.), "cop": (1.5, 5.5), "ramp": (.12, 1.4)}
ABSOLUTE = {"efficiency", "cop", "ramp"}


def scenario_v2(seed, kind, out_of_distribution=False):
    rng = np.random.default_rng(seed)
    base = default_plant()
    ranges = OUT_OF_DISTRIBUTION if out_of_distribution else IN_DISTRIBUTION
    parameters = {key: rng.uniform(*span) * (1 if key in ABSOLUTE else getattr(base, key))
                  for key, span in ranges.items()}
    plant = replace(base, **parameters)
    profiles = ("Cool", "Mixed", "Mild", "Hot")
    weather = profiles[int(rng.integers(len(profiles)))]
    case = generate(seed, kind, plant=plant, weather=weather)
    hours = np.arange(HORIZON + 1) / 12.
    scale = 1.8 if out_of_distribution else 1.
    phase = rng.uniform(0., 2 * np.pi)
    category = int(rng.integers(3))
    if out_of_distribution:
        # Hold back this asymmetric midday shape from the training generator.
        weather_offset = scale * rng.uniform(2, 5) * np.exp(-((hours - 15) / 2.3) ** 2)
    else:
        weather_offset = rng.uniform(.5, 2.) * np.sin((category + 1) * hours * np.pi / 12 + phase)
    occupancy = rng.uniform(7, 13)
    width = rng.uniform(1, 4)
    load_offset = scale * rng.uniform(250, 1400) * np.exp(-((hours - occupancy) / width) ** 2)
    if category == 2:
        load_offset += scale * 650 * ((hours >= 18) & (hours < 21))
    return replace(case, ambient=(np.asarray(case.ambient) + weather_offset).tolist(),
                   load=(np.asarray(case.load) + load_offset).tolist())


def split_path(name):
    if name not in SPLITS_V2:
        raise ValueError(f"Unknown v2 split: {name}")
    return ROOT / "data" / name / "synthetic.json"


def write_splits_v2():
    for name, (start, count) in SPLITS_V2.items():
        scenarios = [
            scenario_v2(start + i, STRESSES[i % len(STRESSES)] if name == "test_ood"
                        else ("sensor_dropout" if i % 12 == 11 else "nominal"), name == "test_ood")
            for i in range(count)
        ]
        path = split_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(case) for case in scenarios]), encoding="utf-8")
        print(f"{name}: {len(scenarios)} new scenarios")


def read_split_v2(name):
    rows = json.loads(split_path(name).read_text(encoding="utf-8"))
    return [Scenario(**(row | {"plant": Plant(**row["plant"])})) for row in rows]


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    write_splits_v2()
