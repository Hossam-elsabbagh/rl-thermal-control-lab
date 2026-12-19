import json

import numpy as np
import pandas as pd
import torch
from streamlit.testing.v1 import AppTest

from pure_v6.data import ROOT
from scripts.compare_recovery_v6 import OUT, paired_completed, source_hash, summarize
from scripts.recovery_control_v6 import RecoveryActor, RecoveryConfig
from scripts.v4_data import sha


def test_recovery_uses_causal_outage_prediction_and_reacquires_measurement():
    control = RecoveryActor(lambda observations: torch.zeros(len(observations)), 0,
                            RecoveryConfig(.5))
    control.reset(np.array([0.]), np.array([15.]))
    args = (np.array([0.]), np.array([False]), np.array([0.]), np.array([15.]))
    room, _, valid = control.estimate(*args)
    assert not valid[0] and room[0] > 0
    assert control.integral[0] == 0
    room, trend, valid = control.estimate(np.array([.2]), np.array([True]), args[2], args[3])
    assert valid[0] and room[0] == .2 and trend[0] == 0


def test_recovery_action_is_finite_bounded_and_corrects_outward_excursion():
    control = RecoveryActor(lambda observations: torch.ones(len(observations)), 0,
                            RecoveryConfig(.6))
    observations = torch.zeros(2, 12)
    observations[:, 1] = 1
    control(observations)
    observations[:, 0] = torch.tensor([.7, -.7])
    torch.testing.assert_close(control(observations), torch.tensor([-1., 1.]))
    observations[:, 1] = 0
    for _ in range(36):
        action = control(observations)
        assert torch.isfinite(action).all() and (action.abs() <= 1).all()


def test_paid_day_pair_excludes_scenarios_with_any_early_shutdown():
    rows = pd.DataFrame({"family": ["ood"] * 6, "scenario": [1, 1, 1, 2, 2, 2],
                         "method": ["Recovery V6", "Recovery V6", "PID"] * 2,
                         "minutes": [1440, 1430, 1440, 1440, 1440, 1440]})
    assert set(paired_completed(rows, "Recovery V6", "PID").scenario) == {2}


def test_recovery_holdout_evidence_matches_episodes_and_hashes():
    selection = json.loads((OUT / "selection.json").read_text())
    for key, path in {"controller": ROOT / "scripts/recovery_control_v6.py",
                      "protocol": ROOT / "scripts/compare_recovery_v6.py",
                      "holdout": OUT / "holdout.json"}.items():
        assert selection[f"{key}_sha256"] == source_hash(path)
    manifest = json.loads((OUT / "holdout.json").read_text())
    rows = pd.read_csv(OUT / "episodes.csv.gz")
    assert not rows.duplicated(["family", "method", "scenario", "seed"]).any()
    for family, record in manifest.items():
        assert sha((ROOT / record["path"]).read_bytes()) == record["sha256"]
        assert rows[rows.family == family].groupby(["method", "seed"]).size().eq(len(record["identities"])).all()
    pd.testing.assert_frame_equal(pd.read_csv(OUT / "summary.csv"), summarize(rows),
                                  atol=1e-9, rtol=1e-9, check_dtype=False)
    expected = pd.concat([summarize(paired_completed(rows, "Recovery V6", ref)).assign(reference=ref)
                          for ref in ("PID", "Guarded V6")], ignore_index=True)
    pd.testing.assert_frame_equal(pd.read_csv(OUT / "completed_days.csv"), expected,
                                  atol=1e-9, rtol=1e-9, check_dtype=False)


def test_recovery_dashboard_shows_holdout_and_replays_a_development_case():
    app = AppTest.from_file("app_v6.py", default_timeout=45).run()
    app.sidebar.selectbox[0].set_value("Recovery results").run()
    app.selectbox[0].set_value("ood").run()
    assert not app.exception and "Recovery V6" in set(app.dataframe[0].value.method)
    app.sidebar.selectbox[0].set_value("Development comparison").run()
    app.selectbox(key="development_task").set_value("tariff").run()
    app.selectbox(key="development_controller").set_value("Recovery V6").run()
    app.button[0].click().run()
    assert not app.exception and set(app.dataframe[0].value.method) == {"PID", "Recovery V6"}
