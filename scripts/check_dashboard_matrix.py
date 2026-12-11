import argparse
import math
from itertools import product

from streamlit.testing.v1 import AppTest

from environment.scenarios import ROOT
from scripts.evaluation import write_csv


def check_dashboard():
    dashboard = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    dashboard.radio(key="objective").set_value("24-hour study").run()
    assert not dashboard.exception

    def selectbox(label):
        return next(item for item in dashboard.selectbox if item.label == label)

    profiles = list(selectbox("Ambient profile").options)
    disturbances = list(selectbox("Disturbance").options)
    checkpoint = next(label for label in selectbox("PPO checkpoint").options if "seed 11 · complete" in label)
    expected = {"Thermostat", "PID", "PPO"}
    rows = []
    for profile, disturbance, supervised in product(profiles, disturbances, (False, True)):
        selectbox("Ambient profile").select(profile)
        selectbox("Disturbance").select(disturbance)
        selectbox("PPO checkpoint").select(checkpoint)
        dashboard.multiselect[0].set_value(sorted(expected))
        dashboard.checkbox[0].set_value(supervised)
        dashboard.button[0].click().run()
        assert not dashboard.exception and not dashboard.error, (profile, disturbance, supervised)
        result = dashboard.session_state["simulation_result"]
        records, traces, model, actual_safety = result.records, result.traces, result.model, result.supervise
        assert actual_safety == supervised
        assert model[1]["seed"] == 11 and model[1]["complete"]
        assert {record["Controller"] for record in records} == expected
        for record in records:
            trace = [point for point in traces if point["Controller"] == record["Controller"]]
            assert trace and trace[-1]["end_reason"] in ("horizon", "catastrophic")
            assert math.isclose(trace[-1]["cumulative_kwh"], record["kwh"], abs_tol=1e-10)
            assert not supervised or record["fallback"] == sum(point["safety_override"] for point in trace)
            assert supervised or record["fallback"] == 0
            rows.append({"ambient": profile, "disturbance": disturbance, "supervised": supervised, **record})
        assert any(button.proto.label == "Download simulation CSV" for button in dashboard.get("download_button"))
        if disturbance == disturbances[-1] and supervised:
            print(f"Verified {profile} with all {len(disturbances)} disturbance options.", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test every dashboard preset in both supervision states.")
    parser.parse_args()
    rows = check_dashboard()
    output = ROOT / "results" / "final_notebook" / "dashboard_presets.csv"
    write_csv(output, rows)
    print(f"Verified {len(rows) // 3} dashboard configurations and {len(rows)} controller outcomes.")
