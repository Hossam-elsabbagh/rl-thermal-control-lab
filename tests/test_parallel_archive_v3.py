from environment.scenarios import read_split
from scripts.tariff_report_v3 import evaluate_archived_family


def test_parallel_archive_evaluation_preserves_episode_metrics_and_order():
    cases = read_split("test")[:2]
    validation = read_split("validation")[:1]
    serial = evaluate_archived_family([], 500_000, "test", cases, validation, jobs=1)
    parallel = evaluate_archived_family([], 500_000, "test", cases, validation, jobs=2)
    assert parallel == serial
