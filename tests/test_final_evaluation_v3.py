import pytest

from scripts.final_evaluation_v3 import EpisodeLedger, INCUMBENT, SOURCE, final_comparisons, full_selection, sha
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


def test_final_learned_reference_pairs_the_same_training_seed():
    common = {"task": "tariff", "split": "test_final_v3", "scenario": "fixture",
              "successful": True, "minutes_outside": 0., "kwh": 2.}
    rows = [common | {"controller": name, "seed": None, "cost": 8.}
            for name in ("PID", "Nominal MPC", "Oracle MPC")]
    for name, seed, cost in ((INCUMBENT, 11, 10.), (INCUMBENT, 29, 30.),
                             ("candidate", 11, 11.), ("candidate", 29, 28.)):
        rows.append(common | {"controller": name, "seed": seed, "cost": cost})
    matched = next(r for r in final_comparisons(rows)
                   if r["baseline"] == INCUMBENT and r["metric"] == "cost")
    assert matched["pairs"] == 2
    assert matched["scenarios"] == 1
    assert matched["ppo_minus_baseline"] == pytest.approx(-.5)
    assert (matched["seed_min_difference"], matched["seed_max_difference"]) == (-2., 1.)


def test_final_gate_accepts_published_goal_and_randomized_selection_formats():
    assert full_selection(SOURCE / "goal_selection.json").startswith("goal_")
    assert full_selection(SOURCE / "randomized_selection.json").startswith("randomized_")


def test_final_digests_are_checkout_portable_and_preserve_binary_policy_bytes(tmp_path):
    for suffix, equal in ((".json", True), (".zip", False)):
        path = tmp_path / ("artifact" + suffix)
        path.write_bytes(b"one\r\ntwo\r\n")
        windows = sha(path)
        path.write_bytes(b"one\ntwo\n")
        assert (windows == sha(path)) is equal
