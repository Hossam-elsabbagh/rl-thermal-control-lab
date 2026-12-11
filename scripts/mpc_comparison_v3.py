"""Tune fair MPC power and temperature tradeoffs on archived validation only."""
import argparse
from itertools import product
from statistics import mean

from controllers.mpc_v3 import AdaptiveMPC
from controllers.tariff import ThermalMPC
from environment.scenarios import ROOT, default_plant, read_split
from environment.scenarios_v2 import read_split_v2
from environment.tariff import load_tariff
from scripts.evaluation import write_csv
from scripts.train_tariff import selection
from scripts.train_tariff_v3 import tariff_episode


OUT = ROOT / "results/v3"


def controller(name, case, tariff, margin):
    if name == "nominal_mpc":
        return ThermalMPC(default_plant(), tariff, margin=margin), {}
    if name == "adaptive_mpc":
        return AdaptiveMPC(tariff, margin=margin), {"identify": True}
    if name == "oracle_mpc":
        return ThermalMPC(case.plant, tariff, margin=margin), {}
    raise ValueError(f"Unknown MPC controller {name}")


def run_episodes(cases, name, margin, tariff):
    for case in cases:
        policy, options = controller(name, case, tariff, margin)
        _, result = tariff_episode(policy, case, options, tariff=tariff)
        yield {"case": case.identifier, "stress_type": case.kind, "controller": name,
               "margin_c": margin, "oracle_only": name == "oracle_mpc", **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("frozen", "randomized"), default="frozen")
    args = parser.parse_args()
    profile = args.profile
    splits = ("test", "robustness") if profile == "frozen" else ("test_v2", "test_ood")
    read = read_split if profile == "frozen" else read_split_v2
    validation = read("validation" if profile == "frozen" else "validation_v2")
    tariff = load_tariff()
    all_validation, all_test = [], []
    for name in ("nominal_mpc", "adaptive_mpc", "oracle_mpc"):
        trials = {}
        for margin in (.15, .35, .65):
            trials[margin] = list(run_episodes(validation, name, margin, tariff))
            all_validation.extend(trials[margin])
        selected = min(trials, key=lambda margin: selection(trials[margin]))
        print(f"{name}: validation selected a {selected:.2f}°C margin.", flush=True)
        for split in splits:
            all_test.extend({"split": split, **r} for r in run_episodes(read(split), name, selected, tariff))
    write_csv(OUT / f"mpc_{profile}_validation.csv", all_validation)
    write_csv(OUT / f"mpc_{profile}_archived_test.csv", all_test)
    totals = []
    for split, name in product(splits, ("nominal_mpc", "adaptive_mpc", "oracle_mpc")):
        rows = [r for r in all_test if r["split"] == split and r["controller"] == name]
        totals.append({"split": split, "controller": name, "scenarios": len(rows),
                       "cost": mean(r["cost"] for r in rows), "successful": mean(r["successful"] for r in rows),
                       "minutes_outside": mean(r["minutes_outside"] for r in rows),
                       "selected_margin_c": rows[0]["margin_c"]})
    write_csv(OUT / f"mpc_{profile}_summary.csv", totals)


if __name__ == "__main__":
    main()