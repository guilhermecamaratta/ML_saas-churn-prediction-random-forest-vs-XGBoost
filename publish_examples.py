"""Copy the shareable, synthetic outputs of a finished run into the repository showcase."""
import argparse
import gzip
import shutil
from pathlib import Path

import pandas as pd

from settings import DEFAULT_RUN, ROOT


def export_examples(run, destination):
    results = run / "results"
    destination.mkdir(exist_ok=True, parents=True)
    for name in ("metrics.json", "dashboard.html"):
        shutil.copyfile(results / name, destination / name)
    shutil.copytree(results / "visuals", destination / "visuals", dirs_exist_ok=True)
    for name in ("daily_activity_sample.csv", "training_sample.csv"):
        shutil.copyfile(run / "data" / name, destination / name)
    for name in ("current_predictions", "test_predictions"):
        source = results / f"{name}.csv"
        pd.read_csv(source, nrows=100).to_csv(destination / f"{name}_sample.csv", index=False)
        # Stream the complete CSV. A fixed gzip timestamp keeps exports reproducible.
        with source.open("rb") as src, (destination / f"{name}.csv.gz").open("wb") as dst:
            with gzip.GzipFile(fileobj=dst, mode="wb", mtime=0) as archive:
                shutil.copyfileobj(src, archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--destination", type=Path, default=ROOT / "showcase")
    args = parser.parse_args()
    export_examples(args.run_dir, args.destination)
