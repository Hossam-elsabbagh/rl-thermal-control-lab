"""V4 local dashboard. Only the archived summaries and development simulations are exposed."""
import json
import pandas as pd
import streamlit as st

from scripts.v4_train import OUT, MODELS, CFG, pool, rollout, design


def main():
    st.set_page_config(page_title="Thermal Control Lab · V4",layout="wide")
    st.title("Thermal Control Lab")
    st.caption("V4 · Single-zone simulation · CPU confirmation policies")
    page = st.radio("Workspace",["Research results","Experiment"],horizontal=True,key="area")
    selection = json.loads((OUT/"selection.json").read_text())["recipes"]
    if page=="Research results":
        st.subheader("Locked evaluation")
        df = pd.read_csv(OUT/"final/summary.csv")
        domain = st.selectbox("Test family",list(df.family.unique()),key="domain")
        on = st.toggle("Supervision",False)
        view = df[(df.family==domain)&(df.supervised==on)].copy()
        view.loc[view.task=="goal",["cost","study"]] = float("nan")
        view.loc[view.task=="tariff","median_win_minutes"] = float("nan")
        st.dataframe(view[["task","controller","success","catastrophes","median_win_minutes",
                           "cost","kwh","outside","mae","study"]],hide_index=True,use_container_width=True)
        st.caption("Success is a held goal for goal episodes or a completed day with at most 14.4 minutes outside for tariff. Study also requires MAE ≤ 0.8 °C. Compare cost only for equivalent horizons.")
        st.image(str(OUT/"day.png"),caption="Validation B · first scenario and first confirmation seed")
        return
    task = st.radio("Task",["Goal","Study","Tariff"],horizontal=True,key="task")
    kind = "goal" if task=="Goal" else st.selectbox("Policy family",["tariff","cross","stress"],key="family")
    m = json.loads((MODELS/(selection[kind]["confirmed"]+".json")).read_text())
    domain = st.selectbox("Validation A",CFG["evaluation"][kind])
    bank=pool("a",domain)
    case=st.selectbox("Scenario",range(len(bank.cases)),format_func=lambda i:bank.cases[i].identifier)
    seed=st.selectbox("Training seed",m["seeds"])
    baselines=json.loads((OUT/f"{kind}_baselines.json").read_text())
    label=st.selectbox("Controller",[m["name"],*baselines])
    supervised=st.checkbox("Safety supervisor",False)
    if label=="Oracle MPC":
        st.warning("Privileged access to the true simulated equipment. Diagnostic only.")
    if task=="Study":
        st.caption("The selected tariff controller is scored under the stricter study rule on the same continuous trajectory.")
    if st.button("Run experiment",type="primary",key="run"):
        metrics=[]
        traces=[]
        for key in dict.fromkeys([label,"PID"]):
            learned=key==m["name"]
            weights=m["theta"][m["seeds"].index(seed)] if learned else baselines[key]["weights"]
            options=dict(horizon=m["horizon"]) if learned else dict(gains=baselines[key]["gains"])
            trace=[]
            result=rollout(bank,design(m["name"]),key,weights,ids=[case],supervise=supervised,
                           trace=trace,**options)
            table=pd.DataFrame(trace,columns=["step","Temperature (°C)","Command","Energy (kWh)","Cost","Price"])
            traces.append(table.assign(controller=key))
            metrics.append(dict(controller=key,**{k:result[k][0] for k in ("success","catastrophic","mae","outside","kwh","cost","minutes")}))
            if task=="Study":
                metrics[-1]["success"]=result["study"][0]
            if task=="Goal":
                metrics[-1].pop("cost")
        st.dataframe(pd.DataFrame(metrics),hide_index=True,use_container_width=True)
        t=pd.concat(traces)
        for y in ("Temperature (°C)","Command","Energy (kWh)","Price"):
            st.line_chart(t,x="step",y=y,color="controller",height=320,use_container_width=True)
        st.download_button("Download trajectories",t.to_csv(index=False),"v4_trajectory.csv")


if __name__=="__main__":
    main()
