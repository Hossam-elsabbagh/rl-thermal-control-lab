import numpy as np

from environment.scenarios import read_split
from environment.scenarios_v2 import SPLITS_V2, read_split_v2, scenario_v2


def test_v2_splits_are_independent_and_reproducible():
    archived = {case.seed for name in ("train", "validation", "test", "robustness") for case in read_split(name)}
    seen = set()
    for split, (start, count) in SPLITS_V2.items():
        cases = read_split_v2(split)
        seeds = {case.seed for case in cases}
        assert len(seeds) == count
        assert not (seeds & (archived | seen))
        seen |= seeds
        actual = cases[0]
        replay = scenario_v2(start, actual.kind, split == "test_ood")
        assert actual.kind == replay.kind and actual.missing == replay.missing
        np.testing.assert_allclose(tuple(vars(actual.plant).values()), tuple(vars(replay.plant).values()),
                                   rtol=1e-12)
        for feature in ("ambient", "load", "noise"):
            np.testing.assert_allclose(getattr(actual, feature), getattr(replay, feature), rtol=1e-12, atol=1e-12)
