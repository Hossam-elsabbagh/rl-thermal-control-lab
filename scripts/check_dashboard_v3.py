"""Exercise the goal, study and tariff tabs with Streamlit's headless runner."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from scripts.evaluation import write_csv


ROOT = Path(__file__).resolve().parents[1]


def button(app, label):
    return next(widget for widget in app.button if widget.label == label)


def check_dashboard(*, include_smoke=False):
    app = AppTest.from_file(str(ROOT / "app_v3.py"), default_timeout=120).run()
    rows = []
    for objective in ("Goal challenge", "24-hour study"):
        app.radio(key="objective").set_value(objective).run()
        if objective == "Goal challenge":
            next(w for w in app.selectbox if w.label == "Goal reward").set_value("Time penalty").run()
            checkpoint = next(w for w in app.selectbox if w.label == "PPO checkpoint")
            checkpoint.set_value(next(name for name in checkpoint.options if name.startswith("V3 confirmation")))
        next(w for w in app.multiselect if w.label == "Controllers").set_value(["Thermostat", "PID", "PPO"])
        button(app, "Run simulation").click().run()
        assert not app.exception and not app.error, (objective, list(app.error), list(app.exception))
        result = app.session_state["simulation_result"]
        assert len(result.records) == 3 and result.traces
        if objective == "Goal challenge":
            assert result.goal.reward_mode == "time_penalty"
            assert result.manifest["ppo_checkpoint"].startswith("models/v3/goal/confirm_")
        rows.append({"task": objective, "scenarios": 1, "controller_outcomes": len(result.records), "passed": True})
    if include_smoke:
        app.checkbox(key="v3_show_smokes").set_value(True).run()
    options = app.multiselect(key="v3_controls").options
    want = ["PID", "Nominal MPC", "Adaptive MPC", "Oracle MPC (true plant)"]
    for label in ("Recurrent PPO for randomized plants", "Residual PPO with feed-forward PID"):
        want.append(next(name for name in options if name.startswith(label) and "seed 11" in name
                         and ("smoke" in name) == include_smoke))
    app.multiselect(key="v3_controls").set_value(want)
    app.selectbox(key="v3_schedule").set_value("Flat price")
    button(app, "Run V3 tariff experiment").click().run()
    assert not app.exception and not app.error, (list(app.error), list(app.exception))
    result = app.session_state["tariff_v3_result"]
    assert result["schedule"] == "Flat price" and len(set(result["prices"])) == 1
    assert [row["Controller"] for row in result["rows"]] == want
    assert all("tariff_rule_success" in row and "study_rule_success" in row for row in result["rows"])
    rows.append({"task": "Tariff", "scenarios": 1, "controller_outcomes": len(result["rows"]), "passed": True})
    if (ROOT / "results/v3/final/release_hashes.json").is_file():
        from ui.research_v3 import COHORTS

        assert app.selectbox(key="v3_cohort").options == list(COHORTS)
        for cohort in COHORTS:
            app.selectbox(key="v3_cohort").set_value(cohort).run()
            assert not app.error and not app.exception, (cohort, list(app.error), list(app.exception))
            assert app.selectbox(key="v3_cohort").value == cohort
        assert app.session_state["tariff_v3_result"]["schedule"] == "Flat price"
        rows.append({"task": "Saved research views", "scenarios": 0, "controller_outcomes": 0, "passed": True})
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-smoke", action="store_true")
    args = parser.parse_args()
    rows = check_dashboard(include_smoke=args.include_smoke)
    write_csv(ROOT / "results/v3/dashboard_headless_checks.csv", rows)
    print(f"Verified {len(rows)} dashboard tasks.")
