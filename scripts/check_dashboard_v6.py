"""Headless end-to-end exercise of V6 controls and report views."""
from streamlit.testing.v1 import AppTest

from pure_v6.data import RESULTS,write


def main():
    app=AppTest.from_file("app_v6.py",default_timeout=45).run()
    assert not app.exception and app.dataframe
    workspace=app.sidebar.selectbox[0]
    workspace.set_value("Training and stress").run()
    assert not app.exception and app.dataframe
    app.sidebar.selectbox[0].set_value("Development comparison").run()
    assert not app.exception
    for task in ("goal","tariff"):
        app.selectbox(key="development_task").set_value(task).run()
        for controller in ("Tier A","PID","V4 structured") if task=="goal" else (
                "Tier A","PID","Nominal MPC","Oracle MPC","V4 structured","V4 hybrid"):
            app.selectbox(key="development_controller").set_value(controller).run()
            app.button[0].click().run()
            assert not app.exception and app.dataframe, (task,controller)
    write(RESULTS/"dashboard_verification.json",{"simulation_controller_combinations":9,"result_views":2,
            "checks":"Streamlit headless API, data tables and development actions"})
    print("V6 dashboard passed.")


if __name__=="__main__":
    main()
