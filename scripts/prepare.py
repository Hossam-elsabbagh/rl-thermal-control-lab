from environment.scenarios import ROOT, read_split, write_splits
from scripts.evaluation import tune, write_csv
from scripts.train import save_json


def main():
    write_splits()
    best, trials = tune(read_split("validation"))
    directory = ROOT / "results" / "metrics"
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / "baseline_parameters.json", best)
    write_csv(directory / "baseline_validation_grid.csv", trials)
    print(best)


if __name__ == "__main__":
    main()

