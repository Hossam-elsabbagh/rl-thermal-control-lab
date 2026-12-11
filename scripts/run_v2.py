"""Reproduce the v2 smoke pipeline or the full planned experiment matrix."""
import argparse
import subprocess
import sys

from environment.scenarios import ROOT


def run(*parts):
    subprocess.run([sys.executable, "-m", *parts], check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--include-sac", action="store_true")
    parser.add_argument("--include-forecast-ablation", action="store_true")
    args = parser.parse_args()
    run("pytest", "-q")
    run("scripts.baseline_v2")
    run("scripts.diagnose_goal_reward")
    run("scripts.train", "--mode", "quick", "--variant", "goal_reward_fixed", "--steps", "4000", "--workers", "8", "--resume")
    run("scripts.evaluate_goal_v2", "--smoke")
    run("environment.scenarios_v2")
    run("scripts.check_forecast_features")
    run("scripts.train_tariff", "--smoke", "--resume")
    run("scripts.evaluate_tariff", "--smoke")
    if not args.full:
        return
    run("scripts.train", "--mode", "full", "--variant", "goal_reward_fixed", "--resume")
    run("scripts.convert_goal_checkpoints")
    run("scripts.evaluate_goal_v2")
    run("scripts.train_tariff", "--resume")
    algorithms = ["--algorithm", "ppo"]
    if args.include_sac:
        run("scripts.train_tariff", "--algorithm", "sac", "--smoke", "--resume")
        run("scripts.evaluate_tariff", "--smoke", "--algorithm", "sac")
        run("scripts.train_tariff", "--algorithm", "sac", "--resume")
        algorithms += ["--algorithm", "sac"]
    run("scripts.evaluate_tariff", *algorithms)
    run("scripts.plot_tariff_v2", "tariff_frozen_24_ppo" + ("_sac" if args.include_sac else ""))
    run("scripts.train_tariff", "--split-profile", "randomized", "--smoke", "--resume")
    run("scripts.train_tariff", "--split-profile", "randomized", "--resume")
    run("scripts.evaluate_tariff", "--split-profile", "randomized")
    run("scripts.plot_tariff_v2", "tariff_randomized_24_ppo")
    run("scripts.sensitivity_v2")
    if args.include_forecast_ablation:
        run("scripts.train_tariff", "--forecast", "12", "--smoke", "--resume")
        run("scripts.evaluate_tariff", "--forecast", "12", "--smoke")
        run("scripts.train_tariff", "--forecast", "12", "--resume")
        run("scripts.evaluate_tariff", "--forecast", "12")


if __name__ == "__main__":
    main()
