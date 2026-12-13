import pandas as pd
from scripts.v4_selection import summarize


def test_cluster_repetition_preserves_bound():
    d=pd.DataFrame(dict(scenario=["a","b"],success=[True,False],minutes=[20,40],
                        catastrophic=[False,True],outside=[0.,5.],cost=[1.,2.]))
    assert summarize(d,"goal")["lcb"]==summarize(pd.concat([d]*5),"goal")["lcb"]
