import pytest

from scripts.evidence_v3 import holm
from scripts.final_splits_v3 import verify


def test_holm_is_step_down_and_keeps_input_order():
    assert holm([.04, .005, .01, .5]) == pytest.approx([.08, .02, .03, .5])
    assert holm([.4, .4, .01]) == pytest.approx([.8, .8, .03])
    with pytest.raises(ValueError):
        holm([float("nan")])


def test_final_inputs_exist_and_match_manifest_without_running_them():
    assert set(verify()) == {"test_final_v3", "robustness_final_v3", "randomized_final_v3", "ood_final_v3"}
