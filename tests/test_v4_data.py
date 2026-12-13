import pytest
from scripts.v4_data import distinct, cases


def test_overlap_guard():
    for pair in [(1, "y"), (2, "x")]:
        with pytest.raises(ValueError):
            distinct({"one": [(1, "x")], "two": [pair]})
    with pytest.raises(ValueError):
        cases("test", "final")
