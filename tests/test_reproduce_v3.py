from collections import Counter

from scripts import reproduce_v3


def test_parallel_training_runs_unique_smokes_before_their_full_runs(monkeypatch):
    calls = []
    monkeypatch.setattr(reproduce_v3, "WORKER_LIMIT", 3)
    monkeypatch.setattr(reproduce_v3, "run", lambda *args: calls.append(args))
    variants = ("randomized_first", "randomized_second")
    reproduce_v3.train("scripts.train_tariff_v3", variants)
    recorded = [(args[args.index("--variant") + 1], args[args.index("--seed") + 1], "--smoke" in args)
                for args in calls]
    assert len(recorded) == len(set(recorded))
    assert Counter(variant for variant, _, _ in recorded) == {name: 10 for name in variants}
    assert max(index for index, entry in enumerate(recorded) if entry[0] == variants[0]) < min(
        index for index, entry in enumerate(recorded) if entry[0] == variants[1])
    for variant, seed, smoke in recorded:
        if smoke:
            assert recorded.index((variant, seed, True)) < recorded.index((variant, seed, False))
