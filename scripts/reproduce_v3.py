"""Run v3 CPU reproduction with the current Python environment."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
GOAL = ("goal_normalized", "goal_optimizer", "goal_entropy", "goal_scaled",
        "goal_shaped", "goal_curriculum", "goal_reference")
CROSS_PLANT = ("randomized_history", "randomized_recurrent", "randomized_identification",
               "randomized_curriculum", "randomized_reference")
CONTROL = ("frozen_ppo_24", "frozen_residual_ff", "frozen_bc_mpc")
STRESS = ("stress_scheduled", "stress_lagrangian", "stress_projection")
ALGORITHMS = ("frozen_sac_24", "frozen_recurrent", "frozen_ppo_0", "frozen_ppo_12", "frozen_ppo_24")
JOURNAL_LOCK = Lock()
WORKER_LIMIT = 3


def run(*parts):
    command = [sys.executable, "-m", *parts]
    print(subprocess.list2cmdline(command), flush=True)
    start = perf_counter()
    result = subprocess.run(command, cwd=ROOT, check=False)
    log = ROOT / "results/v3/reproduction_steps.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL_LOCK, log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"module_and_arguments": parts, "seconds": perf_counter() - start,
                                 "exit_code": result.returncode}) + "\n")
    result.check_returncode()


def train(module, variants, *, smoke_only=False):
    options = [part for name in variants for part in ("--variant", name)]
    if smoke_only:
        run(module, "--smoke", "--resume", *options, "--seed", "11")
        return
    if WORKER_LIMIT == 1:
        run(module, "--smoke", "--resume", *options)
        run(module, "--resume", *options)
        return

    config_name = "training_v3.json" if module == "scripts.train_goal_v3" else "training_tariff_v3.json"
    config = json.loads((ROOT / "config" / config_name).read_text(encoding="utf-8"))
    config = config.get("goal", config)
    seeds = config["seeds"]
    budget = config["full_steps"]
    task = "goal" if module == "scripts.train_goal_v3" else "tariff"

    def seed_run(variant, seed):
        tag = Path(task) / f"candidate_{budget}" / variant / f"seed_{seed}"
        model = ROOT / "models/v3" / tag
        result = ROOT / "results/v3" / tag
        completed = []
        for folder in (model, result):
            record = folder / "progress.json"
            completed.append(json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {})
        if all(row.get("steps") == budget and row.get("seed") == seed and row.get("variant") == variant
               for row in completed):
            best = model / completed[0]["best"] / "policy.zip"
            if best.is_file() and (result / "validation.jsonl").is_file():
                return
        args = ("--variant", variant, "--seed", str(seed), "--resume")
        run(module, "--smoke", *args)
        run(module, *args)

    print(f"Running at most {WORKER_LIMIT} independent CPU seeds at once. Budgets and seeds are unchanged.", flush=True)
    # The cross-plant and goal ablations are tried in the declared variant order.
    sequential_variants = module == "scripts.train_goal_v3" or any(name.startswith("randomized_") for name in variants)
    batches = [(name,) for name in variants] if sequential_variants else [variants]
    with ThreadPoolExecutor(max_workers=WORKER_LIMIT) as pool:
        for batch in batches:
            jobs = [pool.submit(seed_run, name, seed) for name in batch for seed in seeds]
            try:
                for done in as_completed(jobs):
                    done.result()
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise


def smoke():
    run("pytest", "-q")
    run("scripts.final_splits_v3", "--verify")
    train("scripts.train_goal_v3", ("goal_normalized",), smoke_only=True)
    train("scripts.train_tariff_v3", ("randomized_oracle", "randomized_recurrent"), smoke_only=True)


def goal():
    train("scripts.train_goal_v3", GOAL)
    run("scripts.goal_report_v3", "--select")
    choice = json.loads((ROOT / "results/v3/goal_selection.json").read_text())["variant"]
    run("scripts.train_goal_v3", "--stage", "confirm", "--variant", choice, "--resume")
    run("scripts.goal_report_v3", "--evaluate-confirmation", "--validation-energy")
    run("scripts.goal_evidence_v3")
    run("scripts.goal_training_windows_v3")


def cross_plant():
    train("scripts.train_tariff_v3", ("randomized_oracle",))
    run("scripts.plant_oracle_audit_v3")
    train("scripts.train_tariff_v3", CROSS_PLANT)
    run("scripts.check_forecast_features_v3")
    run("scripts.tariff_report_v3", "--validation-progress")
    run("scripts.tariff_report_v3", "--evaluate", "--sensitivity")


def control():
    run("scripts.behavior_cloning_v3")
    train("scripts.train_tariff_v3", CONTROL)
    run("scripts.mpc_comparison_v3", "--profile", "frozen")
    run("scripts.mpc_comparison_v3", "--profile", "randomized")
    run("scripts.tariff_mechanism_v3")
    run("scripts.tariff_family_v3", "--family", "control", "--evaluate", "--jobs", str(WORKER_LIMIT))
    run("scripts.tariff_mechanism_v3", "--v3-control")


def stress():
    run("environment.stress_scenarios_v3")
    train("scripts.train_tariff_v3", STRESS)
    run("scripts.tariff_family_v3", "--family", "stress", "--evaluate", "--jobs", str(WORKER_LIMIT))
    run("scripts.stress_breakdown_v3", "--require-v3-stress")


def algorithms():
    train("scripts.train_tariff_v3", ALGORITHMS)
    run("scripts.tariff_family_v3", "--family", "algorithms", "--evaluate", "--jobs", str(WORKER_LIMIT))


def main():
    global WORKER_LIMIT
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--smoke", action="store_true")
    target.add_argument("--full", action="store_true")
    target.add_argument("--stage", choices=("goal", "cross_plant", "control", "stress", "algorithms"))
    parser.add_argument("--jobs", type=int, default=WORKER_LIMIT,
                        help="Maximum parallel CPU seeds, with one Torch thread per training process.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least one.")
    WORKER_LIMIT = args.jobs
    phases = {"goal": goal, "cross_plant": cross_plant, "control": control, "stress": stress, "algorithms": algorithms}
    if args.smoke:
        smoke()
    elif args.stage:
        phases[args.stage]()
        run("pytest", "-q")
    else:
        print("The full CPU schedule can exceed a day. Each training job prints its estimate and saves checkpoints.",
              flush=True)
        published = (ROOT / "results/v3/final/release_hashes.json").is_file()
        if published:
            run("scripts.final_evaluation_v3", "--verify-published")
        run("scripts.baseline_v3")
        run("pytest", "-q")
        run("scripts.final_splits_v3", "--verify")
        run("scripts.evidence_v3")
        run("scripts.target_baseline_v3")
        run("pytest", "-q")
        for task in phases.values():
            task()
            run("pytest", "-q")
        run("scripts.check_dashboard_v3")
        run("scripts.size_report_v3")
        run("scripts.thermal_audit_v3")
        if published:
            run("scripts.final_evaluation_v3", "--verify-published")
        else:
            run("scripts.final_evaluation_v3")
        run("scripts.render_final_docs_v3")
        run("pytest", "-q")


if __name__ == "__main__":
    main()
