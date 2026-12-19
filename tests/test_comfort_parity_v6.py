import json

import pandas as pd
from streamlit.testing.v1 import AppTest

from scripts.comfort_parity_v6 import CANDIDATE, OUT, PRIORITY, hashes, score, summarize


def test_frozen_parity_evidence():
    assert hashes() == json.loads((OUT / "selection.json").read_text())["hashes"]
    episodes = pd.read_csv(OUT / "episodes.csv.gz")
    assert not episodes.duplicated(["family", "method", "scenario", "seed"]).any()
    expected = pd.read_csv(OUT / "summary.csv")
    pd.testing.assert_frame_equal(expected, summarize(episodes), check_dtype=False)
    actual = score(episodes[episodes.family.isin(PRIORITY)], [CANDIDATE])[0]
    saved = json.loads((OUT / "decision.json").read_text())
    assert actual["parity"] == saved["parity"]
    assert actual["qualified"] == saved["qualified"]


def test_parity_dashboard():
    app = AppTest.from_file("app_v6.py", default_timeout=45).run()
    app.sidebar.selectbox[0].set_value("Comfort parity experiment").run()
    assert not app.exception and CANDIDATE in set(app.dataframe[0].value.method)
