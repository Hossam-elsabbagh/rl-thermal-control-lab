"""Protect the Kaggle comparison from incomplete or unpaired reports."""
import pandas as pd
import pytest

from scripts.v4_kaggle_compare import METHODS, SEEDS, check_cells, paired


def sample():
    return pd.DataFrame([dict(method=m, seed=s, scenario=sc, success=True, study=True,
                              cost=10., outside=0., mae=.8, catastrophic=False, kwh=3.)
                         for m in METHODS for s in SEEDS for sc in ["a", "b"]])


def test_kaggle_require_complete_grid():
    df = sample()
    check_cells(df, ["a","b"])
    for bad in [df.iloc[1:], pd.concat([df, df.iloc[:1]]), df.assign(seed=0)]:
        with pytest.raises(ValueError, match="keys"):
            check_cells(bad, ["a","b"])
    with pytest.raises(ValueError, match="Success labels"):
        check_cells(df.assign(outside=14.5), ["a","b"])
    with pytest.raises(ValueError, match="Success labels"):
        check_cells(df.assign(mae=.801), ["a","b"])


def test_paired_cluster_is_a_day():
    df = sample().query("method == 'ppo'")
    ref = df.drop_duplicates("scenario")
    candidate = df.assign(cost=df.scenario.map({"a": 14., "b": 10.}))
    row = next(paired(candidate, ref))
    assert row["metric"] == "cost" and row["scenarios"] == 2
    assert (row["delta"],row["low"],row["high"],row["percent"]) == (2.,0.,4.,20.)
    with pytest.raises(ValueError, match="Scenario mismatch"):
        list(paired(candidate, ref.iloc[1:]))
