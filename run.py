"""Run the whole telecom churn experiment, from the UCI download to the illustrated results."""
import argparse
from pathlib import Path

import pandas as pd

from data import clean, download, split
from settings import DEFAULT_RUN, MODEL_NAMES, SEED
from train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--jobs", type=int, default=6, help="CPU workers per model")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="Folder for generated files")
    args = parser.parse_args()
    if args.jobs < 1 or args.seed < 0:
        parser.error("Choose one or more workers and a nonnegative seed.")
    rows = clean(pd.read_csv(download(args.run_dir / "data")))
    summary = train(args.run_dir, rows, split(rows, args.seed), args.seed, args.jobs)
    for key, name in MODEL_NAMES.items():
        test = summary["models"][key]["test"]
        print(f"{name}: precision {test['precision']:.1%}, recall {test['recall']:.1%}, F1 {test['f1']:.3f}")
    from report import build_report
    build_report(args.run_dir)
    print(f"Open {args.run_dir.resolve() / 'results' / 'dashboard.html'}", flush=True)


if __name__ == "__main__":
    main()
