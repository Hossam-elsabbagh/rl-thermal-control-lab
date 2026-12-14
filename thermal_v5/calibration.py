"""Chronological identification of a simple one-zone envelope from measured or synthetic data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["timestamp","indoor_c","outdoor_c","thermal_w","internal_w"]


def load(path):
    data = pd.read_parquet(path) if path.suffix.lower()==".parquet" else pd.read_csv(path)
    if not set(COLUMNS)<=set(data):
        raise ValueError("Missing required telemetry columns")
    if not data.timestamp.astype(str).str.contains(r"(?:Z|[+-]\d{2}:\d{2})$").all():
        raise ValueError("Use explicit timezone offsets or UTC Z")
    data = data[COLUMNS].copy()
    data.timestamp = pd.to_datetime(data.timestamp,format="mixed",utc=True)
    if not data.timestamp.is_monotonic_increasing or data.timestamp.duplicated().any():
        raise ValueError("Expected unique chronological records")
    data[COLUMNS[1:]] = data[COLUMNS[1:]].apply(pd.to_numeric,errors="raise")
    data.replace([np.inf,-np.inf],np.nan,inplace=True)
    observed = data.indoor_c.dropna()
    if not observed.between(-50,80).all() or not data.outdoor_c.dropna().between(-90,65).all():
        raise ValueError("Temperature readings must be plausible values in Celsius")
    return data


def design(data,max_gap):
    # Both ends of each transition come from the same chronological partition.
    dt = data.timestamp.diff().dt.total_seconds().to_numpy()[1:]
    t,a,q,g = data[COLUMNS[1:]].to_numpy().T
    x = np.column_stack([a[:-1]-t[:-1],(q[:-1]+g[:-1])/1000])
    y = np.diff(t)/dt
    usable = np.isfinite(x).all(axis=1)&np.isfinite(y)&(dt<=max_gap)&(dt>0)
    return x[usable],y[usable],dt[usable]


def estimate(data,max_gap=600):
    a,b = int(.6*len(data)),int(.8*len(data))
    parts = [design(part,max_gap) for part in (data.iloc[:a],data.iloc[a:b],data.iloc[b:])]
    x,y,_ = parts[0]
    if len(y)<12 or any(len(y)<3 for _,y,_ in parts) or np.linalg.matrix_rank(x)<2:
        raise ValueError("Insufficient observations or equipment excitation")
    beta = np.linalg.lstsq(x,y,rcond=None)[0]
    if np.any(beta<=0):
        raise ValueError("Nonphysical estimate. Check units, excitation and omitted disturbances.")
    capacity = 1000/beta[1]
    conductance = beta[0]*capacity
    rmse = [float(np.sqrt(np.mean(((u@beta-v)*dt)**2))) for u,v,dt in parts]
    rng = np.random.default_rng(426)
    blocks = np.array_split(np.arange(len(y)),max(3,len(y)//24))
    samples = []
    for _ in range(300):
        take = np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        draw = np.linalg.lstsq(x[take],y[take],rcond=None)[0]
        if np.all(draw>0) and np.linalg.matrix_rank(x[take])==2:
            samples.append((1000/draw[1],1000*draw[0]/draw[1]))
    return dict(capacity_j_per_k=capacity,conductance_w_per_k=conductance,
          one_step_rmse_c=dict(zip(("train","validation","test"),rmse)),
          usable_transitions=[len(y) for _,y,_ in parts],rows=len(data),
          missing_by_column=data.isna().sum().to_dict(),
          valid_bootstraps=len(samples),
          intervals95=np.percentile(samples,[2.5,97.5],axis=0).tolist() if samples else None)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("--provenance",choices=["synthetic","supplied-measurements"],required=True)
    args=p.parse_args()
    print(json.dumps(estimate(load(args.input))|{"provenance":args.provenance,
          "sha256":hashlib.sha256(args.input.read_bytes()).hexdigest()},indent=2,allow_nan=False))
