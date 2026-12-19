import json

import pandas as pd
import torch
from streamlit.testing.v1 import AppTest

from pure_v6.data import ROOT
from scripts.compare_guard_v6 import OUT, compare, source_hash, summarize
from scripts.guarded_control_v6 import GuardConfig, GuardedActor
from scripts.v4_data import sha


def test_guard_limits_authority_uses_latest_sample_and_tracks_faults():
    def actor(observation):
        return torch.ones(len(observation))

    guard = GuardedActor(actor, 0, GuardConfig(.8, 1.2, .25, .8))
    frames = torch.zeros((3, 24))
    frames[:, 0] = 10  # Stale temperatures must have no effect on the guard.
    frames[:, 13] = 1
    frames[1, 12] = 0.42
    frames[2, 13] = 0
    frames[2, 14] = -0.4
    frames[2, 23] = 1 / 12
    action = guard(frames)
    torch.testing.assert_close(action, torch.tensor([.25, -1., -.4]))
    frames[2, 23] = .5
    assert guard(frames)[2].item() == 0


def test_delivery_evidence_recomputes_from_episode_rows():
    config = json.loads((OUT / "selection.json").read_text())
    assert config["controller_sha256"] == source_hash()
    assert config["protocol_sha256"] == source_hash(ROOT / "scripts/compare_guard_v6.py")
    manifest = json.loads((OUT / "holdout.json").read_text())
    rows = pd.read_csv(OUT / "holdout_episodes.csv.gz")
    for family, record in manifest.items():
        assert sha((ROOT / record["path"]).read_bytes()) == record["sha256"]
        assert rows.loc[rows.family == family, "scenario"].nunique() == len(record["identities"])
    assert not rows.duplicated(["family", "method", "scenario", "seed"]).any()
    assert rows.groupby(["family", "method", "seed"]).size().eq(120).all()
    for label, calculate in [("summary", summarize), ("paired", compare)]:
        saved = pd.read_csv(OUT / f"holdout_{label}.csv")
        pd.testing.assert_frame_equal(saved, calculate(rows), check_dtype=False, atol=1e-9, rtol=1e-9)


def test_guarded_report_and_simulator_are_available():
    app = AppTest.from_file("app_v6.py", default_timeout=45).run()
    app.sidebar.selectbox[0].set_value("Guarded tariff results").run()
    app.selectbox[0].set_value("ood").run()
    assert not app.exception and "Guarded V6" in set(app.dataframe[0].value.method)
    app.sidebar.selectbox[0].set_value("Development comparison").run()
    app.selectbox(key="development_task").set_value("tariff").run()
    app.selectbox(key="development_family").set_value("robustness").run()
    app.selectbox(key="development_controller").set_value("Guarded V6").run()
    app.button[0].click().run()
    assert not app.exception and set(app.dataframe[0].value.method) == {"PID", "Guarded V6"}
