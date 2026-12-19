import json

import pandas as pd
import torch
from streamlit.testing.v1 import AppTest

from pure_v6.data import ROOT
from scripts.compare_comfort_v6 import CANDIDATE, OUT, PRIORITY, hashes, paired, score, summarize
from scripts.comfort_control_v6 import ComfortActor, ComfortConfig
from scripts.v4_data import sha


def test_comfort_controller_respects_operational_bounds_during_sensor_loss():
    controller = ComfortActor(lambda rows: torch.zeros(len(rows)), 0, ComfortConfig())
    inputs = torch.zeros(3, 12)
    inputs[:, 1] = 1
    inputs[:, 5] = torch.tensor([.6, -.6, 0.])
    controller(inputs)
    inputs[:, 0] = torch.tensor([.65, -.65, 0.])
    torch.testing.assert_close(controller(inputs), torch.tensor([-1., 1., 0.]))
    inputs[:, 1] = 0
    for _ in range(36):
        actions = controller(inputs)
        assert torch.isfinite(actions).all()
        assert (actions.abs() <= 1.).all()


def test_frozen_comfort_results_reproduce_metrics_and_budget_decision():
    selected = json.loads((OUT / "selection.json").read_text())
    assert hashes() == selected["hashes"]
    manifest = json.loads((OUT / "holdout.json").read_text())
    data = pd.read_csv(OUT / "episodes.csv.gz")
    assert not data.duplicated(["family", "method", "scenario", "seed"]).any()
    for family, record in manifest.items():
        assert sha((ROOT / record["path"]).read_bytes()) == record["sha256"]
        assert data[data.family == family].groupby(["method", "seed"]).size().eq(len(record["identities"])).all()
    for name, function in (("summary", summarize), ("paired", paired)):
        pd.testing.assert_frame_equal(pd.read_csv(OUT / f"{name}.csv"), function(data),
                                      check_dtype=False, rtol=1e-9, atol=1e-9)
    saved = json.loads((OUT / "decision.json").read_text())
    assert saved["candidate"] == CANDIDATE
    actual = score(data[data.family.isin(PRIORITY)], [CANDIDATE])[0]
    for key in ("qualified", "improves_both"):
        assert actual[key] == saved[key]
    for key in ("ood_gain", "stress_gain", "ood_cost_delta", "stress_cost_delta", "excess_shutdown_rate"):
        assert abs(actual[key] - saved[key]) < 1e-9


def test_comfort_dashboard_has_report_and_development_replay():
    app = AppTest.from_file("app_v6.py", default_timeout=45).run()
    app.sidebar.selectbox[0].set_value("Comfort results").run()
    app.selectbox[0].set_value("ood").run()
    assert not app.exception and CANDIDATE in set(app.dataframe[0].value.method)
    app.sidebar.selectbox[0].set_value("Development comparison").run()
    app.selectbox(key="development_task").set_value("tariff").run()
    app.selectbox(key="development_controller").set_value(CANDIDATE).run()
    app.button[0].click().run()
    assert not app.exception and set(app.dataframe[0].value.method) == {"PID", CANDIDATE}
