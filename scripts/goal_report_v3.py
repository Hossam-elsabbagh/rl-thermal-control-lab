"""Rank goal candidates on validation and evaluate a separately trained confirmation."""
import argparse
import json
import re
from statistics import mean

import torch

from environment.scenarios import read_split
from environment.temperature_env import FIXED_GOAL
from scripts.evaluation import simulate
from scripts.goal_diagnostics_v3 import write_rows
from scripts.train import load_best, save_json
from scripts.train_goal_v3 import MODELS, RESULTS, configuration


def validation_rows(category, budget, variants, seeds):
    for variant in variants:
        for seed in seeds:
            run = RESULTS / "goal" / category / variant / f"seed_{seed}"
            record_path = run / "progress.json"
            if not record_path.exists():
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record["steps"] != budget:
                continue
            validations = [json.loads(line) for line in (run / "validation.jsonl").read_text().splitlines()]
            selected_step = int(record["best"].split("_")[1])
            selected = next(row for row in validations if row["steps"] == selected_step)
            yield {"variant": variant, "seed": seed, "steps": budget, "checkpoint": selected_step,
                   "validation_success": selected["validation_wins"] / selected["validation_scenarios"],
                   "validation_scenarios": selected["validation_scenarios"],
                   "validation_catastrophic": selected["validation_catastrophic"],
                   "seconds": record["seconds"], "evidence": "smoke" if category == "smoke" else "validation"}


def select(rows, variants, seeds):
    by_variant = {variant: [row for row in rows if variant == row["variant"]] for variant in variants}
    if any({row["seed"] for row in group} != set(seeds) for group in by_variant.values()):
        raise ValueError("Every declared candidate at the same budget must complete all seeds before selection.")

    def key(item):
        variant, group = item
        rates = [row["validation_success"] for row in group]
        return (-sum(rate >= .9 for rate in rates), -mean(rates),
                sum(row["validation_catastrophic"] for row in group), variant)

    return min(by_variant.items(), key=key)[0]


def validation_replay(candidates, confirmation, budget):
    """Measure energy and exposure for each selected checkpoint on the same validation cases."""
    torch.set_num_threads(1)
    cases = read_split("validation")
    for stage, rows in (("candidate", candidates), ("confirm", confirmation)):
        for row in rows:
            directory = MODELS / "goal" / f"{stage}_{budget}" / row["variant"] / f'seed_{row["seed"]}'
            policy = load_best(directory)
            try:
                outcomes = [simulate(policy, case, False, None, goal=FIXED_GOAL, task="goal")[1] for case in cases]
            finally:
                policy.normalization.close()
            if (mean(r["successful"] for r in outcomes) != row["validation_success"]
                    or sum(r["catastrophic"] for r in outcomes) != row["validation_catastrophic"]):
                raise ValueError(f"Validation replay disagrees with the selected goal checkpoint: {directory}")
            yield {"stage": stage, **row, "kwh": mean(r["kwh"] for r in outcomes),
                   "minutes_outside": mean(r["minutes_outside"] for r in outcomes),
                   "elapsed_minutes": mean(r["hours"] for r in outcomes) * 60}


def evaluate_confirmation(variant, budget, seeds):
    for seed in seeds:
        policy = load_best(MODELS / "goal" / f"confirm_{budget}" / variant / f"seed_{seed}")
        try:
            for scenario in read_split("test"):
                for supervised in (False, True):
                    _, metric = simulate(policy, scenario, supervised, None, goal=FIXED_GOAL, task="goal")
                    yield {"variant": variant, "seed": seed, "scenario": scenario.identifier,
                           "supervised": supervised, **metric}
        finally:
            policy.normalization.close()


def main():
    cfg = configuration()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=cfg["variants"], action="append")
    parser.add_argument("--budget", type=int, default=cfg["full_steps"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--evaluate-confirmation", action="store_true")
    parser.add_argument("--validation-energy", action="store_true")
    args = parser.parse_args()
    variants = args.variant or list(cfg["variants"])
    budget = cfg["smoke_steps"] if args.smoke else args.budget
    category = "smoke" if args.smoke else f"candidate_{budget}"
    rows = list(validation_rows(category, budget, variants, cfg["seeds"]))
    if rows:
        write_rows(RESULTS / f"goal_{category}_attempts.csv", rows)
    if args.smoke and (args.select or args.evaluate_confirmation or args.validation_energy):
        parser.error("Smoke results are evidence of execution only.")
    selection_path = RESULTS / "goal_selection.json"
    if args.select:
        candidate = select(rows, variants, cfg["seeds"])
        selection = {"variant": candidate, "candidate_budget": budget, "variants": variants,
                     "seeds": cfg["seeds"], "ranking": "seeds at >=0.9 wins, mean wins, catastrophic count"}
        if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
            raise ValueError("The validation selection is already locked.")
        save_json(selection_path, selection)
        print(f"Validation selected {candidate}")
    if args.evaluate_confirmation or args.validation_energy:
        selected = json.loads(selection_path.read_text(encoding="utf-8"))["variant"]
        if not re.fullmatch(r"goal_[a-z]+", selected) or selected not in cfg["variants"]:
            raise ValueError("Unknown goal candidate in locked selection.")
        confirmed = list(validation_rows(f"confirm_{budget}", budget, [selected], cfg["seeds"]))
        if len(confirmed) != len(cfg["seeds"]):
            raise ValueError("All five confirmation seeds at the same budget must complete first.")
        if args.validation_energy:
            if len(rows) != len(variants) * len(cfg["seeds"]):
                raise ValueError("Complete all candidate seeds before summarizing energy on validation.")
            write_rows(RESULTS / "goal_validation_per_seed.csv", list(validation_replay(rows, confirmed, budget)))
    if args.evaluate_confirmation:
        write_rows(RESULTS / "goal_confirmation_validation.csv", confirmed)
        write_rows(RESULTS / "goal_archived_test_confirmation.csv",
                   list(evaluate_confirmation(selected, budget, cfg["seeds"])))


if __name__ == "__main__":
    main()
