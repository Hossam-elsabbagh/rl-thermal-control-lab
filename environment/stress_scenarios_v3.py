"""Separate stress environments for training and operating-point selection."""
import json
from dataclasses import asdict

from environment.plant import Plant
from environment.scenarios import ROOT, STRESSES, Scenario, generate


STRESS_SPLITS = {"train": (85_000, 60), "validation": (86_000, 20)}


def path_for(role):
    if role not in STRESS_SPLITS:
        raise ValueError(f"Unknown stress development split {role!r}")
    return ROOT / "data" / f"stress_{role}_v3" / "synthetic_v3.json"


def read_stress(role):
    content = json.loads(path_for(role).read_text(encoding="utf-8"))
    return [Scenario(**(row | {"plant": Plant(**row["plant"])})) for row in content]


def freeze():
    for role, (first, size) in STRESS_SPLITS.items():
        cases = [asdict(generate(first + offset, STRESSES[offset % len(STRESSES)])) for offset in range(size)]
        buffer = json.dumps(cases, separators=(",", ":"), allow_nan=False).encode("utf-8")
        path = path_for(role)
        if path.exists():
            if path.read_bytes() != buffer:
                raise ValueError(f"Frozen stress split differs from generator: {path}")
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(buffer)
        print(f"{role}: {size} distinct stress scenarios")


if __name__ == "__main__":
    freeze()