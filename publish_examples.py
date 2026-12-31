"""Copy the shareable outputs of a finished run into the repository showcase."""
import argparse
import shutil
from pathlib import Path

from settings import DEFAULT_RUN, ROOT

FILES = ("metrics.json", "splits.csv", "test_predictions.csv", "stability.json", "stability.csv", "dashboard.html")


def export_examples(run, destination):
    destination.mkdir(exist_ok=True, parents=True)
    for name in FILES:
        shutil.copyfile(run / "results" / name, destination / name)
    shutil.copytree(run / "results" / "visuals", destination / "visuals", dirs_exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--destination", type=Path, default=ROOT / "showcase")
    args = parser.parse_args()
    export_examples(args.run_dir, args.destination)
