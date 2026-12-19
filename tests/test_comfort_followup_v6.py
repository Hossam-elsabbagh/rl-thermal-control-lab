import json

import pandas as pd
from streamlit.testing.v1 import AppTest

from scripts.comfort_followup_v6 import OUT, PRIORITY, ROOT, hashes, paired, summarize
from scripts.v4_data import sha


def test_followup_evidence():
    selection = json.loads((OUT / "selection.json").read_text())
    assert selection["hashes"] == hashes()
    rows = pd.read_csv(OUT / "episodes.csv.gz")
    assert not rows.duplicated(["family", "method", "scenario", "seed"]).any()
    for family, record in json.loads((OUT / "holdout.json").read_text()).items():
        assert sha((ROOT / record["path"]).read_bytes()) == record["sha256"]
        assert rows[rows.family == family].scenario.nunique() == len(record["identities"])
    for name, calculate in (("summary", summarize), ("paired", paired)):
        pd.testing.assert_frame_equal(pd.read_csv(OUT / f"{name}.csv"), calculate(rows),
                                      check_dtype=False, rtol=1e-9, atol=1e-9)
    assert set(pd.read_csv(OUT / "cost_bounds.csv").family) == set(PRIORITY)


def test_followup_dashboard():
    app = AppTest.from_file("app_v6.py", default_timeout=45).run()
    app.sidebar.selectbox[0].set_value("Comfort follow-up").run()
    app.selectbox[0].set_value("ood").run()
    assert not app.exception and "Comfort Follow-up" in set(app.dataframe[0].value.method)
