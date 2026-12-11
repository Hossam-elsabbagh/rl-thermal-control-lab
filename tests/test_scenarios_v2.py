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
        assert cases[0] == scenario_v2(start, cases[0].kind, split == "test_ood")
