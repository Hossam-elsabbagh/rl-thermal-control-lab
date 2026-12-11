"""Freeze versioned test inputs once. No trainer imports these splits."""
import argparse
import hashlib
import json
from dataclasses import asdict

from environment.scenarios import ROOT, SPLITS, STRESSES, generate, read_split
from environment.scenarios_v2 import SPLITS_V2, read_split_v2, scenario_v2
from scripts.baseline_v3 import OUTPUT

SPLITS_FINAL = {
    "test_final_v3": (81_000, 32),
    "robustness_final_v3": (82_000, 40),
    "randomized_final_v3": (83_000, 32),
    "ood_final_v3": (84_000, 40),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def final_path(split):
    if split not in SPLITS_FINAL:
        raise ValueError(f"Unknown final split {split!r}")
    return ROOT / "data" / split / "synthetic_v3.json"


def verify():
    expected = json.loads((OUTPUT / "final_split_manifest.json").read_text(encoding="utf-8"))
    used = {case.seed for name in SPLITS for case in read_split(name)}
    used.update(case.seed for name in SPLITS_V2 for case in read_split_v2(name))
    for name, (first, count) in SPLITS_FINAL.items():
        path = final_path(name)
        record = expected[name]
        assert record["sha256"] == digest(path)
        rows = json.loads(path.read_text(encoding="utf-8"))
        seeds = [row["seed"] for row in rows]
        assert seeds == list(range(first, first + count))
        assert not used.intersection(seeds)
        used.update(seeds)
    return expected


def freeze():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = OUTPUT / "final_split_manifest.json"
    if metadata.exists():
        return verify()
    manifest = {}
    for name, (first, count) in SPLITS_FINAL.items():
        path = final_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Refusing to replace an existing holdout: {path}")
        stress = name in ("robustness_final_v3", "ood_final_v3")
        randomized = name in ("randomized_final_v3", "ood_final_v3")
        rows = []
        for offset in range(count):
            kind = STRESSES[offset % len(STRESSES)] if stress else "nominal"
            seed = first + offset
            case = scenario_v2(seed, kind, out_of_distribution=stress) if randomized else generate(seed, kind)
            rows.append(asdict(case))
        path.write_bytes(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        manifest[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path),
                          "scenarios": count, "first_seed": first}
    metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(verify() if arguments.verify else freeze(), indent=2))
