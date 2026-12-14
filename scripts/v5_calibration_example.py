"""Produce a labeled synthetic calibration fixture and fit it end to end."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from thermal_v5.calibration import estimate, load


def main():
    n=240
    rng=np.random.default_rng(470041)
    outdoor=rng.normal(22,3,n)
    thermal=rng.normal(0,1500,n)
    gains=np.full(n,280.)
    temperature=[22.]
    for i in range(n-1):
        flow=175*(outdoor[i]-temperature[-1])+thermal[i]+gains[i]
        temperature.append(temperature[-1]+300*flow/1.7e6)
    frame=pd.DataFrame({"timestamp":pd.date_range("2025-07-01",periods=n,freq="5min",tz="UTC")
                        .strftime("%Y-%m-%dT%H:%M:%SZ"),"indoor_c":temperature,
                        "outdoor_c":outdoor,"thermal_w":thermal,"internal_w":gains})
    data=Path("data/v5_calibration_synthetic/example.csv")
    data.parent.mkdir(parents=True,exist_ok=True)
    with data.open("x",encoding="utf8",newline="") as stream:
        frame.to_csv(stream,index=False)
    result=estimate(load(data))|{"provenance":"synthetic",
                                 "truth":{"capacity_j_per_k":1.7e6,"conductance_w_per_k":175.}}
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
