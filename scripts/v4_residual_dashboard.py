"""Exercise the dashboard only on development cases and saved result tables."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app_v4 import HYBRID, ZERO, RESIDUAL
from scripts.v4_data import ROOT, write


def check(legacy_only=False):
    app = AppTest.from_file(str(ROOT/"app_v4.py"),default_timeout=90).run()
    assert not app.exception and app.dataframe
    rows = []
    app.radio(key="area").set_value("Experiment").run()
    for task in ("Goal","Study","Tariff"):
        app.radio(key="task").set_value(task).run()
        if task=="Goal":
            assert HYBRID not in app.selectbox(key="controller").options
        app.button(key="run").click().run()
        assert not app.exception and len(app.dataframe[0].value)==2
        rows.append(dict(task=task,controller=app.dataframe[0].value.controller.iloc[0]))
    if legacy_only:
        print(rows)
        return
    for task in ("Study","Tariff"):
        app.radio(key="task").set_value(task).run()
        for family in ("tariff","stress","cross"):
            app.selectbox(key="family").set_value(family).run()
            for label in (HYBRID,ZERO):
                app.selectbox(key="controller").set_value(label).run()
                app.checkbox[0].set_value(label==ZERO)
                app.button(key="run").click().run()
                assert not app.exception
                metrics = app.dataframe[0].value
                assert list(metrics.controller)==[label,"PID"]
                assert np.isfinite(metrics[["cost","kwh","mae","minutes","outside"]]).all().all()
                rows.append(dict(task=task,family=family,controller=label,
                                 supervised=app.checkbox[0].value))
    app.radio(key="area").set_value("GRU-PPO audit").run()
    summary = pd.read_csv(RESIDUAL/"audit_summary.csv")
    for family,g in summary.groupby("domain"):
        app.selectbox(key="audit_family").set_value(family).run()
        app.selectbox(key="reference").set_value("PID").run()
        assert not app.exception and len(app.metric)==4
        assert len(app.dataframe[0].value)==len(g)
        assert app.metric[1].value==f"{g[g.method=='residual'].study.iloc[0]:.2%}"
        rows.append(dict(page="audit",domain=family))
    write(RESIDUAL/"dashboard.json",dict(checks=rows))
    print("Passed",len(rows),"dashboard checks")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--legacy-only",action="store_true")
    check(parser.parse_args().legacy_only)
