import pytest

from scripts.final_evaluation_v3 import EpisodeLedger
from scripts.tariff_report_v3 import success_rules


def test_success_rules_keep_cost_and_center_tracking_separate():
    metrics = {"completed": True, "minutes_outside": 14.4, "mae": .9, "cost": 10.}
    assert success_rules(metrics) == {"tariff_rule_success": True, "study_rule_success": False}
    assert success_rules(metrics | {"mae": .8}) == {"tariff_rule_success": True, "study_rule_success": True}
    assert success_rules(metrics | {"minutes_outside": 14.4001})["tariff_rule_success"] is False
    assert not any(success_rules(metrics | {"completed": False, "minutes_outside": 0., "mae": 0.}).values())


def test_final_ledger_reuses_a_completed_measurement_without_evaluating_again(tmp_path):
    ledger = EpisodeLedger(tmp_path / "ledger.sqlite")
    try:
        assert ledger.run("case", lambda: {"value": 13.}) == {"value": 13.}
        assert ledger.run("case", lambda: pytest.fail("Episode was evaluated twice.")) == {"value": 13.}
    finally:
        ledger.connection.close()


def test_interrupted_holdout_episode_has_no_automatic_retry(tmp_path):
    ledger = EpisodeLedger(tmp_path / "ledger.sqlite")

    def interrupted():
        raise RuntimeError("interrupted")

    try:
        with pytest.raises(RuntimeError, match="interrupted"):
            ledger.run("case", interrupted)
        with pytest.raises(ValueError, match="already attempted"):
            ledger.run("case", lambda: pytest.fail("An attempted episode must remain recorded."))
    finally:
        ledger.connection.close()