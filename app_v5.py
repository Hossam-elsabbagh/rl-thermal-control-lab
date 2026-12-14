"""Read-only evidence and interactive simulation dashboard."""
from pathlib import Path
import urllib.error
import urllib.request
import json

import pandas as pd
import streamlit as st

from thermal_v5.experiment import Fault, Scenario, run

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/"results/v5/standard_release"
PAGES = ("System Overview","Live Thermal Simulation","Controller Comparison","Reinforcement Learning",
         "Sensor Health","Forecast Analysis","Energy and Cost","Safety and Faults",
         "Fault Injection Lab","Multi-Zone Visualization","Shadow Mode","Experiment Tracking",
         "System Configuration","Model Performance","Deployment Readiness")


def evidence(name):
    path = RESULTS/name
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def simulation_controls(fault_lab=False):
    with st.form("experiment"):
        a,b,c = st.columns(3)
        days = a.selectbox("Duration in days",[1,7,30,90])
        family = b.selectbox("Scenario",["typical","winter","heatwave","unseen"])
        controller = c.selectbox("Controller",["forecast_pi","pi","forecast_free"])
        faults = st.multiselect("Simulated faults",
                 ["frozen","drift","missing","disconnect","delay","reject","power_loss",
                  "stale_forecast","missing_forecast","actuator_stuck","restart"],
                 default=["frozen","reject"] if fault_lab else [])
        submitted = st.form_submit_button("Run simulation")
    if submitted:
        changes = tuple(Fault(f,100,124) for f in faults)
        with st.spinner("Integrating both zones"):
            st.session_state.v5_run = run(Scenario(52012,family,days,changes),controller,trace=True)
        st.session_state.v5_cursor = 0
        st.session_state.v5_play = False


def thermal(metrics, rows):
    a,b,c,d = st.columns(4)
    a.metric("Mean error",f"{metrics['mae']:.2f} °C")
    b.metric("Comfort time",f"{metrics['comfort_fraction']:.1%}")
    c.metric("Energy",f"{metrics['kwh']:.1f} kWh")
    d.metric("Cost",f"{metrics['cost']:.2f} sim. units")
    left,middle,right = st.columns(3)
    if left.button("Play"):
        st.session_state.v5_play=True
    if middle.button("Pause"):
        st.session_state.v5_play=False
    if right.button("Restart playback"):
        st.session_state.v5_cursor=0
    speed=st.select_slider("Playback speed",options=[1,4,12,48],value=12)

    @st.fragment(run_every=.5 if st.session_state.get("v5_play",False) else None)
    def plot():
        cursor = st.session_state.get("v5_cursor",0)
        if st.session_state.get("v5_play",False):
            cursor=min(cursor+speed,len(rows)-1)
            st.session_state.v5_cursor=cursor
        selected = st.slider("Time step",0,len(rows)-1,cursor,key="display_step") if not st.session_state.get("v5_play") else cursor
        window=rows[max(0,selected-288):selected+1]
        frame=pd.DataFrame({"Hour":[r["hour"] for r in window],"Zone 1":[r["indoor"][0] for r in window],
                            "Zone 2":[r["indoor"][1] for r in window],
                            "Lower comfort":20.,"Target":22.,"Upper comfort":24.})
        st.line_chart(frame,x="Hour",height=340)
        st.caption(f"Hour {rows[selected]['hour']:.2f} · Outdoor {rows[selected]['outdoor']:.1f} °C")
        st.dataframe(pd.DataFrame(rows[selected]["zones"])[["zone","state","proposed","approved","applied"]],
                     hide_index=True,use_container_width=True)
    plot()


def recent(mode=False):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8765/status",timeout=.5) as response:
            payload=json.load(response)
        if not mode or payload.get("mode")=="shadow":
            return payload
    except (OSError,ValueError,urllib.error.URLError):
        pass
    return None


def main():
    st.set_page_config(page_title="Thermal Control Lab · V5",layout="wide")
    st.markdown("""<style>
    div[data-testid="stMetric"] {border:1px solid #8a99ad55;border-radius:18px;padding:14px;}
    div[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;}
    .stButton button:active {transform:scale(.98);}
    @media (prefers-reduced-motion: reduce) {.stButton button:active {transform:none;}}
    </style>""",unsafe_allow_html=True)
    page=st.sidebar.selectbox("Workspace",PAGES)
    st.title(page)
    st.caption("V5 · Synthetic simulation and mock equipment")
    saved=st.session_state.get("v5_run")
    if page=="System Overview":
        payload=recent()
        st.success("Simulation mode available")
        st.json(payload if payload else {"mode":"simulation","service":"offline","physical_commands":False})
    elif page in ("Live Thermal Simulation","Fault Injection Lab"):
        simulation_controls(page=="Fault Injection Lab")
        if st.session_state.get("v5_run"):
            metrics,rows=st.session_state.v5_run
            thermal(metrics,rows)
            if page=="Fault Injection Lab":
                st.dataframe(metrics["faults"])
    elif page in ("Controller Comparison","Model Performance"):
        data=evidence("scenarios.csv")
        if data.empty:
            st.info("Run the standard evaluation to load the comparison.")
        else:
            keys=["family","controller"]
            st.dataframe(data.groupby(keys)[["cost","mae","outside_minutes","peak_kw","fallbacks"]].mean(),
                         use_container_width=True)
            st.dataframe(evidence("paired.csv"),use_container_width=True)
    elif page=="Reinforcement Learning":
        data=evidence("learning.csv")
        if not data.empty:
            data["Round"]=data.groupby("learning_seed").cumcount()
            data["Seed"]=data.learning_seed.astype(str)
            st.line_chart(data,x="Round",y="reward",color="Seed")
        st.caption("Each round selects a forecast PI setting and receives a simulated daily utility.")
    elif page in ("Sensor Health","Forecast Analysis","Safety and Faults","Energy and Cost","Multi-Zone Visualization"):
        if not saved:
            st.info("Run a mock simulation in Live Thermal Simulation.")
            return
        metrics,rows=saved
        events=pd.DataFrame([z|{"hour":r["hour"],"faults":", ".join(r["faults"])}
                             for r in rows for z in r["zones"]])
        if page=="Sensor Health":
            st.dataframe(events[["hour","zone","before","sensor_issues","faults"]])
        elif page=="Forecast Analysis":
            st.dataframe(events[["hour","zone","forecast_issue","faults"]])
        elif page=="Safety and Faults":
            st.dataframe(events[["hour","zone","state","reason","proposed","approved","transmitted","applied"]])
        elif page=="Energy and Cost":
            st.line_chart(pd.DataFrame(rows)[["hour","cumulative_cost","cumulative_energy"]],x="hour")
            st.json({k:metrics[k] for k in ("kwh","peak_kw","cost","demand_cost","wear_cost","switches")})
        else:
            thermal(metrics,rows)
    elif page=="Shadow Mode":
        snapshot=recent(mode=True)
        st.caption("Shadow records proposals and sends zero commands.")
        st.json(snapshot if snapshot else {"status":"no local shadow monitor"})
    elif page=="Experiment Tracking":
        path=RESULTS/"lock.json"
        st.json(json.loads(path.read_text()) if path.exists() else {})
        st.dataframe(evidence("faults.csv"))
    elif page=="System Configuration":
        st.json({"decision_seconds":300,"comfort_c":[20,24],"physical_write":False,
                 "source":"synthetic","default_controller":"forecast_pi"})
    else:
        st.markdown((ROOT/"docs/v5/PRODUCTION_READINESS_REPORT.md").read_text(encoding="utf8")
                    if (ROOT/"docs/v5/PRODUCTION_READINESS_REPORT.md").exists()
                    else "Simulation is available. Site gates require external evidence.")


if __name__=="__main__":
    main()
