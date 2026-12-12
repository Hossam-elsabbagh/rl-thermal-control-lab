"""Run the established dashboard with v3 goal policies and tariff experiments."""
from importlib.util import module_from_spec, spec_from_file_location
import json

import streamlit as st

from app import active_experiment, model_options as archived_options
from environment.scenarios import ROOT
from ui.tariff_lab import tariff_lab as archived_tariff_lab
from ui.tariff_lab_v3 import tariff_lab_v3
from ui.research_v3 import released_research


def model_options(goal_task, reward_mode="legacy"):
    models = archived_options(goal_task, reward_mode)
    if not goal_task or reward_mode != "time_penalty":
        return models
    confirmed = {}
    for path in sorted((ROOT / "models/v3/goal").glob("confirm_*/goal_*/seed_*/progress.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        best = path.parent / row["best"]
        if row["steps"] != row["expected_steps"] or not all(
                (best / file).is_file() for file in ("checkpoint.json", "policy.zip", "normalization.npz")):
            continue
        label = f'V3 confirmation · seed {row["seed"]} · {row["steps"]:,} transitions'
        confirmed[label] = (best, row | {"mode": "V3 confirmation", "complete": True, "torch_device": row["device"]})
    return confirmed | models


def research_workspace(result):
    active_experiment(result)
    released_research()


def tariff_workspace():
    lab, archive = st.tabs(("V3 tariff experiments", "Archived tariff experiments"))
    with lab:
        tariff_lab_v3()
    with archive:
        archived_tariff_lab()

if __name__ == "__main__":
    # Keep each Streamlit rerun local, including concurrent browser sessions.
    spec = spec_from_file_location("dashboard", ROOT / "app.py")
    dashboard = module_from_spec(spec)
    spec.loader.exec_module(dashboard)
    dashboard.model_options = model_options
    dashboard.active_experiment = research_workspace
    dashboard.tariff_lab = tariff_workspace
    dashboard.main()
