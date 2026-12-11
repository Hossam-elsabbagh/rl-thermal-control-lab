from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from controllers.ppo_controller import PPOController
from environment.scenarios import ROOT, read_split
from environment.temperature_env import RewardWeights, TemperatureEnv
from scripts.evaluation import simulate
from scripts.train import load_record, train


def test_short_training_resume_and_frozen_policy(tmp_path):
    path = train("quick", "full_reward", 11, steps=1000, model_root=tmp_path)
    first = load_record(path)
    assert first["steps"] == 1000
    policy = PPOController.load(path / first["latest"])
    scenario = read_split("validation")[0]
    obs, _ = TemperatureEnv(weights=RewardWeights()).reset(options={"scenario": scenario})
    expected = policy(obs)
    reloaded = PPOController.load(path / first["latest"])
    assert expected == reloaded(obs)
    assert -1 <= expected <= 1
    assert not reloaded.normalization.training
    np.testing.assert_array_equal(reloaded.normalization.obs_rms.mean, policy.normalization.obs_rms.mean)
    count = reloaded.normalization.obs_rms.count
    rows, result = simulate(reloaded, scenario)
    assert rows[-1]["end_reason"] in ("horizon", "catastrophic")
    assert result["kwh"] >= 0
    assert reloaded.normalization.obs_rms.count == count
    train("quick", "full_reward", 11, steps=2000, resume=True, model_root=tmp_path)
    assert load_record(path)["steps"] == 2000


@pytest.fixture
def app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    return app.radio(key="objective").set_value("24-hour study").run()


def test_application_baselines_and_csv(app):
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception and not app.error
    records, traces, *_ = app.session_state["simulation_result"]
    assert {m["Controller"] for m in records} == {"PID", "Thermostat"}
    assert len(traces) == 576
    for record in records:
        values = [row for row in traces if row["Controller"] == record["Controller"]]
        assert values[-1]["cumulative_kwh"] == record["kwh"]
    downloads = app.get("download_button")
    assert any(button.proto.label == "Download simulation CSV" for button in downloads)


def test_application_invalid_limits(app):
    minimum = next(item for item in app.number_input if item.label == "Minimum operating temperature (°C)")
    minimum.set_value(23.)
    app.button[0].click().run()
    assert not app.exception
    assert "minimum < target" in app.error[0].value


def test_application_missing_ppo(monkeypatch):
    glob = Path.glob

    def without_models(path, pattern, **kwargs):
        if pattern == "seed_*/progress.json":
            return iter(())
        return glob(path, pattern, **kwargs)

    monkeypatch.setattr(Path, "glob", without_models)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.multiselect[0].select("PPO")
    app.button[0].click().run()
    assert not app.exception
    assert "No saved PPO" in app.error[0].value


def test_application_loads_saved_policy(app):
    checkpoints = app.selectbox[2].options
    if checkpoints == ["No saved PPO checkpoint"]:
        pytest.skip("Train a quick checkpoint before verifying the saved-model application flow.")
    quick = next((label for label in checkpoints if label.startswith("Quick")), checkpoints[0])
    app.selectbox[2].select(quick)
    app.multiselect[0].set_value(["PPO"])
    app.button[0].click().run()
    assert not app.exception and not app.error
    records, traces, _, model, *_ = app.session_state["simulation_result"]
    assert records[0]["Controller"] == "PPO" and len(traces)
    assert (model[0] / "normalization.pkl").is_file()



def test_instantaneous_chart_starts_at_actuation_and_ends_at_actual_stop():
    import pandas as pd

    from app import interval_plot

    trace = pd.DataFrame({"Controller": ["PID", "PID"], "seconds": [300., 432.],
                          "duration_s": [300., 132.], "electrical_w": [900., 450.]})
    series = interval_plot(trace.assign(Hour=trace["seconds"] / 3600), "electrical_w")["PID"]
    assert list(series.index) == [0., 300. / 3600, 432. / 3600]
    assert series.tolist() == [900., 450., 450.]
