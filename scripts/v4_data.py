"""Generate the frozen scenarios once, then audit identities without decoding holdouts."""
import argparse
import gzip
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from environment.plant import Plant
from environment.scenarios import ROOT, STRESSES, Scenario, generate
from environment.scenarios_v2 import scenario_v2, ABSOLUTE, IN_DISTRIBUTION, OUT_OF_DISTRIBUTION

OUT = ROOT / "results/v4"
MODELS = ROOT / "models/v4"
MANIFEST = OUT / "split_manifest.json"
FAMILIES = ("test", "robustness", "randomized", "ood")
NAMES = [f"{f}_{stage}_v4" for stage in ("train", "a", "b", "final") for f in FAMILIES]


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def identifiers(rows):
    return [[r["seed"], sha(json.dumps({k: v for k, v in r.items() if k not in ("seed", "kind")},
                                      sort_keys=True, separators=(",", ":")).encode())] for r in rows]


def generate_cases(family, start, n):
    # Latin hypercube on the equipment parameters before stress multipliers.
    wide = family == "ood"
    ranges = OUT_OF_DISTRIBUTION if wide else IN_DISTRIBUTION
    rng = np.random.default_rng(start)
    strata = {k: (rng.permutation(n) + rng.random(n)) / n for k in ranges}
    for i in range(n):
        seed = start + i
        kind = STRESSES[i % len(STRESSES)] if family in ("robustness", "ood") else "nominal"
        if family in ("test", "robustness"):
            yield generate(seed, kind)
        else:
            case = scenario_v2(seed, kind, wide)
            params = {k: (a + (b-a)*strata[k][i]) * (1 if k in ABSOLUTE else getattr(Plant(), k))
                      for k, (a, b) in ranges.items()}
            if kind in ("high_capacity", "low_capacity"):
                params["capacity"] *= 2 if kind == "high_capacity" else .4
            if kind == "high_conductance":
                params["conductance"] *= 1.9
            yield replace(case, plant=Plant(**params))


def freeze():
    if MANIFEST.exists():
        return audit()
    records = {}
    for j, name in enumerate(NAMES):
        family, stage, _ = name.split("_")
        n = 320 if stage == "train" else 80
        rows = [asdict(c) for c in generate_cases(family, 1400000 + j*10000, n)]
        path = ROOT / "data" / name / "cases.json.gz"
        payload = gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), compresslevel=3, mtime=0)
        path.parent.mkdir(exist_ok=True)
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(path)
        if not path.exists():
            path.write_bytes(payload)
        records[name] = dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(payload),
                             count=n, identities=identifiers(rows))
    write(MANIFEST, records)
    audit()


def distinct(records):
    seen = {}
    for name, ids in records.items():
        for seed, identity in ids:
            for key in (seed, identity):
                if key in seen:
                    raise ValueError(f"Overlap {seen[key]} and {name} for {key}")
                seen[key] = name


def audit():
    manifest = json.loads(MANIFEST.read_text())
    assert set(manifest) == set(NAMES)
    ids = {p.parent.name: identifiers(json.loads(p.read_bytes())) for p in
           sorted((ROOT / "data").glob("*/synthetic*.json"))}
    for name, r in manifest.items():
        # Verify bytes without deserializing any final scenarios.
        blob = (ROOT / r["path"]).read_bytes()
        assert sha(blob) == r["sha256"] and len(r["identities"]) == r["count"]
        if "_final_" not in name:
            assert identifiers(json.loads(gzip.decompress(blob))) == r["identities"]
        ids[name] = r["identities"]
    distinct(ids)
    print("Audited", len(ids), "splits and", sum(map(len, ids.values())), "identities")


def cases(family, stage):
    if stage not in ("train", "a", "b"):
        raise ValueError("Training and validation only")
    rec = json.loads(MANIFEST.read_text())[f"{family}_{stage}_v4"]
    blob = (ROOT / rec["path"]).read_bytes()
    assert sha(blob) == rec["sha256"]
    return decode(blob)


def decode(blob):
    return [Scenario(**(r | {"plant": Plant(**r["plant"])})) for r in json.loads(gzip.decompress(blob))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    freeze() if parser.parse_args().freeze else audit()
