import numpy as np
import pandas as pd
import pytest

from thermal_v5.calibration import estimate,load


def test_calibration_time_split_and_parquet(tmp_path):
    n=140
    rng=np.random.default_rng(18)
    outdoor=rng.normal(20,4,n)
    w=rng.normal(0,1800,n)
    gain=np.full(n,300.)
    temp=[22.]
    for i in range(n-1):
        temp.append(temp[-1]+300*(180*(outdoor[i]-temp[-1])+w[i]+gain[i])/1.5e6)
    frame=pd.DataFrame(dict(timestamp=pd.date_range("2025-01-01",periods=n,freq="5min",tz="UTC")
                                      .strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 indoor_c=temp,outdoor_c=outdoor,thermal_w=w,internal_w=gain))
    csv=tmp_path/"data.csv"
    parquet=tmp_path/"data.parquet"
    frame.to_csv(csv,index=False)
    frame.to_parquet(parquet,index=False)
    for path in (csv,parquet):
        fit=estimate(load(path))
        assert fit["capacity_j_per_k"]==pytest.approx(1.5e6)
        assert fit["conductance_w_per_k"]==pytest.approx(180.)
        assert fit["one_step_rmse_c"]["test"]<1e-10
        assert sum(fit["usable_transitions"])==n-3
    frame.loc[0,"timestamp"]="2025-01-01T00:00:00"
    frame.to_csv(csv,index=False)
    with pytest.raises(ValueError,match="timezone"):
        load(csv)
