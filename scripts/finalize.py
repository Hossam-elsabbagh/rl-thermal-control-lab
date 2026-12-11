import argparse

from scripts.benchmark import benchmark
from scripts.experiments import freeze, run
from scripts.report import main as write_report
from scripts.train import settings
from scripts.verify_artifacts import check_experiment, check_training
from scripts.visualize import plot_study, plot_training


def finalize(mode):
    studies = ("nominal", "robustness", "ablation")
    for study in studies:
        freeze(mode, study)
    check_training(mode)
    for study in studies:
        output, traces = run(mode, study)
        plot_study(output, traces)
        check_experiment(mode, study)
    plot_training(mode)
    benchmark(mode, settings()["seeds"][0])
    write_report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run and verify all frozen studies, and benchmark the saved policy.")
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    finalize(parser.parse_args().mode)

