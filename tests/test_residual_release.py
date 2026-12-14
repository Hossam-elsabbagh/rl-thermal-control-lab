"""Check the published GRU evidence using hashes and recorded episodes only."""
import numpy as np
import pandas as pd

from scripts.v4_residual_audit import (AUDIT, CFG, METRICS, METHODS, N, OUT, RAW, check_selection,
                                      digest, locked_inputs, read, verify)


def test_native_weights_selection_and_evaluation_lock():
    selected = verify()
    check_selection(selected)
    lock = read(AUDIT/"lock.json")
    assert lock["selected"]==selected and not lock["supervision"]
    assert lock["files"]==locked_inputs()
    jobs = pd.read_csv(OUT/"runs.csv").drop_duplicates(["stage","recipe","seed"])
    assert len(jobs)==len(CFG["search"])*len(CFG["recipes"])+len(CFG["confirm"])
    assert jobs.smoke.min()>=4000
    assert (jobs.active_steps<=jobs.planned).all()
    assert (jobs.active_steps>0).all()
    assert read(RAW/"hardware.json")["devices"]==["Tesla T4"]*2


def test_all_recorded_days_reconcile_without_simulation():
    frames = []
    for path in AUDIT.glob("*.csv.gz"):
        assert digest(path)==path.with_suffix(".sha256").read_text()
        if path.name!="limits.csv.gz":
            frames.append(pd.read_csv(path))
    observations = pd.concat(frames)
    keys = ["domain","method","seed"]
    assert not observations.duplicated(keys+["scenario"]).any()
    assert observations.groupby(keys).size().eq(N).all()
    assert set(observations.domain)==set(CFG["domains"])
    methods = {*METHODS,"residual","v4","zero_residual","Thermostat","PID",
               "Feed-forward PID","Nominal MPC","Oracle MPC"}
    assert set(observations.method)==methods
    assert not (observations.study & ~observations.success).any()
    assert not (observations.success & observations.catastrophic).any()
    expected = pd.read_csv(OUT/"audit_seeds.csv").set_index(keys).sort_index()
    pd.testing.assert_frame_equal(observations.groupby(keys)[METRICS].mean(),
                                  expected[METRICS],atol=1e-10,rtol=1e-10)
    paired = pd.read_csv(OUT/"audit_paired.csv")
    assert len(paired)==len(CFG["domains"])*(len(methods)-1)*len(METRICS)
    assert paired.scenarios.eq(N).all()
    assert np.allclose(paired.candidate-paired.reference,paired.delta)
    assert (paired.holm>=paired.p).all() and paired.holm.max()<=1
