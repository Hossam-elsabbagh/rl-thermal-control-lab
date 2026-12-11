"""Run the established dashboard with the v3 tariff workspace."""
import streamlit as st

import app
from ui.tariff_lab import tariff_lab as archived_tariff_lab
from ui.tariff_lab_v3 import tariff_lab_v3


def tariff_workspace():
    lab, archive = st.tabs(("V3 tariff experiments", "Archived tariff experiments"))
    with lab:
        tariff_lab_v3()
    with archive:
        archived_tariff_lab()

if __name__ == "__main__":
    app.tariff_lab = tariff_workspace
    app.main()