import pytest
import pandas as pd

from scripts.audit_release_v3 import check_grid, parse_episode
from scripts.render_final_docs_v3 import OUT, insert_headline, read_csv
from ui.research_v3 import outcomes


def test_release_grid_rejects_a_duplicate_even_if_total_is_correct():
    a, b = ("case", "policy", 1), ("case", "policy", 2)
    check_grid([a, b], [b, a])
    with pytest.raises(ValueError, match="duplicate"):
        check_grid([a, b], [b, b])


def test_release_success_audit_on_archive_and_tampered_row():
    archive = read_csv(OUT / "control_500000_archived_episodes.csv")
    for row in archive:
        parse_episode(row | {"task": "tariff"})
    invalid = "False" if archive[0]["tariff_rule_success"] == "True" else "True"
    with pytest.raises(ValueError, match="Comfort rule"):
        parse_episode(archive[0] | {"task": "tariff", "tariff_rule_success": invalid})


def test_release_summary_replaces_its_own_block_only():
    source = "# Report\n\n## Methods\n\nSource.\n"
    first = insert_headline(source, "Initial text")
    assert first == insert_headline(first, "Initial text")
    revised = insert_headline(first, "Updated result")
    assert "Initial text" not in revised
    assert revised.startswith("# Report\n") and revised.endswith("## Methods\n\nSource.\n")


def test_research_view_keeps_rates_seeds_and_tasks_separate():
    frame = pd.read_csv(OUT / "control_500000_archived_per_seed.csv")
    frame = frame[~frame.supervised].copy()
    frame["task"] = "tariff"
    frame["split"] = "test_final_v3"
    frame["tariff_rule_success"] = frame.tariff_rule_successes / frame.scenarios
    frame["study_rule_success"] = frame.study_rule_successes / frame.scenarios
    frame["catastrophic"] = frame.catastrophic / frame.scenarios
    frame["kwh"] = float("nan")
    other = frame.assign(task="goal")
    summary, detail = outcomes(pd.concat([frame, other]), "Tariff · Nominal")
    assert len(detail) == len(frame)
    assert "Fixed" in set(detail.Seed)
    assert "Goal success (%)" not in summary
    assert summary.loc["PID", "Tariff success (%)"] == 100
    assert summary.loc["PPO with a 24-step forecast", "Tariff cost"] == pytest.approx(
        frame.loc[frame.controller == "frozen_ppo_24", "cost"].mean())
