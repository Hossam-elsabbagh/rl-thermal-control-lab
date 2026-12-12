"""Exercise the goal, study and tariff tabs with Streamlit's headless runner."""
from math import isfinite
from pathlib import Path

from streamlit.testing.v1 import AppTest

from scripts.evaluation import write_csv


ROOT = Path(__file__).resolve().parents[1]


def button(app, label):
    return next(widget for widget in app.button if widget.label == label)


def tariff_matrix():
    """Exercise the development selectors with one published seed per policy."""
    from scripts.tariff_mechanism_v3 import schedules
    from ui.tariff_lab_v3 import LEARNED_NAMES, PROFILES, TARIFF_LABELS

    app = AppTest.from_file(str(ROOT / "app_v3.py"), default_timeout=180).run()
    fixed = ["PID", "Thermostat", "Feed-forward PID", "Nominal MPC", "Adaptive MPC", "Oracle MPC (true plant)"]
    options = app.multiselect(key="v3_controls").options
    learned = [next(item for item in options if item.startswith(label + " · seed 11 · 500,000 steps"))
               for variant, label in LEARNED_NAMES.items() if variant != "frozen_residual_mpc"]
    for profile, (load, split) in PROFILES.items():
        app.selectbox(key="v3_profile").set_value(profile).run()
        case = load(split)[-1].identifier
        for schedule, name in TARIFF_LABELS.items():
            for safety in (False, True):
                selection = fixed + learned
                app.selectbox(key="v3_case").set_value(case)
                app.selectbox(key="v3_schedule").set_value(schedule)
                app.multiselect(key="v3_controls").set_value(selection)
                app.checkbox(key="v3_supervision").set_value(safety)
                button(app, "Run V3 tariff experiment").click().run()
                assert not app.error and not app.exception, (profile, list(app.error), list(app.exception))
                result = app.session_state["tariff_v3_result"]
                assert (result["profile"], result["scenario"], result["schedule"], result["safety"]) == (
                    profile, case, schedule, safety)
                assert tuple(result["prices"]) == tuple(schedules()[name].hourly_prices)
                assert [row["Controller"] for row in result["rows"]] == selection
                assert {row["Controller"] for row in result["traces"]} == set(selection)
                assert all(isfinite(row[key]) for row in result["rows"] for key in ("cost", "minutes_outside", "kwh"))
                print(profile, case, schedule, safety, len(selection), flush=True)
                yield {"profile": profile, "scenario": case, "schedule": schedule, "supervised": safety,
                       "controller_outcomes": len(selection), "trace_rows": len(result["traces"]), "passed": True}


def check_catalog_change():
    """Reproduce a new training seed becoming available while the form is open."""
    from unittest.mock import patch
    import ui.tariff_lab_v3 as lab

    catalog = lab.available_models(False)
    first, added = (next(k for k in catalog if k.startswith(f"PPO with a 12-step forecast · seed {seed} ·"))
                    for seed in (11, 29))
    with patch.object(lab, "available_models", return_value={first: catalog[first]}) as offers:
        app = AppTest.from_file(str(ROOT / "app_v3.py"), default_timeout=120).run()
        requested = ["PID", first]
        app.multiselect(key="v3_controls").set_value(requested)
        offers.return_value = {first: catalog[first], added: catalog[added]}
        button(app, "Run V3 tariff experiment").click().run()
        assert not app.error and not app.exception
        simulated = [r["Controller"] for r in app.session_state["tariff_v3_result"]["rows"]]
        assert simulated == requested, (requested, simulated)
        app.button(key="v3_refresh_models").click().run()
        assert added in app.multiselect(key="v3_controls").options
        print("Verified controller selection during training and explicit checkpoint refresh.")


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--include-smoke", action="store_true")
    mode.add_argument("--matrix", action="store_true", help="Test tariff profiles, schedules and supervision settings.")
    args = parser.parse_args()
    if args.matrix:
        check_catalog_change()
        rows = list(tariff_matrix())
        write_csv(ROOT / "results/v3/dashboard_tariff_matrix.csv", rows)
        print(f"Verified {len(rows)} tariff configurations.")
    else:
        rows = check_dashboard(include_smoke=args.include_smoke)
        write_csv(ROOT / "results/v3/dashboard_headless_checks.csv", rows)
        print(f"Verified {len(rows)} dashboard tasks.")
