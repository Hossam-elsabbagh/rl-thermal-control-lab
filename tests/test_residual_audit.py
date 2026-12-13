from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from environment.scenarios import generate
from scripts.v4_data import MANIFEST, identifiers
from scripts.v4_residual_audit import (Bank, CFG, N, OUT, ROOT, SPLIT, bank, digest,
                                        execute_once, physical_bounds, read)


def test_audit_manifest_and_sources():
    meta = read(OUT/"cases.json")
    assert digest(SPLIT)==meta["sha256"]
    existing = [x for item in read(MANIFEST).values() for x in item["identities"]]
    for path in (ROOT/"data").glob("*/synthetic*.json"):
        existing += identifiers(read(path))
    fresh = identifiers([asdict(c) for c in bank("b").cases])
    for j in (0,1):
        ids = {x[j] for x in meta["identities"]}
        assert len(ids)==meta["count"]==len(CFG["domains"])*N
        assert ids.isdisjoint(x[j] for x in existing+fresh)
        assert {x[j] for x in fresh}.isdisjoint(x[j] for x in existing)
    for name,h in read(OUT/"protocol.json")["source_sha256"].items():
        assert digest(ROOT/name)==h


def test_physical_reachability_and_boundary():
    base = generate(1)
    # No conductance or internal loads. With cooling only, a cold room cannot warm.
    base = replace(base, plant=replace(base.plant,conductance=0.,heat_w=0.),
                   load=[0.]*len(base.load))
    cases = [replace(base,initial=t) for t in (20.,19.,22.,9.)]
    result = physical_bounds(Bank(cases))
    assert np.allclose(result.minimum_outside,[0,1440,0,1440])
    assert result.impossible.tolist()==[False,True,False,True]
    assert result.forced_shutdown.tolist()==[False,False,False,True]
    hot = replace(base, plant=replace(base.plant,heat_w=5000.,cool_w=0.),initial=25.)
    assert physical_bounds(Bank([hot])).minimum_outside.iloc[0]==1440


def test_resume_never_reopens_scored_or_incomplete_batches(tmp_path):
    def fail():
        raise RuntimeError("worker interrupted")
    execute_once(tmp_path,"scored",lambda:pd.DataFrame({"cost":[2.]}))
    execute_once(tmp_path,"scored",fail)
    with pytest.raises(RuntimeError):
        execute_once(tmp_path,"partial",fail)
    with pytest.raises(FileExistsError):
        execute_once(tmp_path,"partial",fail)
    (tmp_path/"scored.csv.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        execute_once(tmp_path,"scored",fail)
