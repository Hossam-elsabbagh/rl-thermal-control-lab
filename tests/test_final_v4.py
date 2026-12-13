import numpy as np
import pandas as pd
from scripts.v4_final import paired


def test_paired_shape_and_zero_null():
    df = pd.DataFrame({"scenario":np.tile(np.arange(80),6),"seed":np.repeat(np.arange(6),80)})
    df = df.assign(task="goal",family="test",supervised=False,controller=np.where(df.seed==0,"PID","learned"),
                   learned=df.seed!=0,success=True,catastrophic=False,minutes=20.,outside=0.,kwh=.4)
    result = paired(df)
    assert result.delta.eq(0).all() and result.holm.eq(1).all()
    assert result.scenarios.eq(80).all()
