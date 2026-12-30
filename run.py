"""Run the entire synthetic SaaS churn experiment from simulation to illustrated results."""
import argparse
from pathlib import Path

from features import make_splits
from score_accounts import score
from settings import DEFAULT_ACCOUNTS, DEFAULT_RUN, SEED
from simulate import simulate
from train import train


def prepare_and_train(run, accounts, seed, jobs):
    print(f"Simulating 365 days for {accounts:,} accounts...", flush=True)
    roster, daily, end_days = simulate(run / "data", accounts, seed)
    print("Building chronological snapshots...", flush=True)
    splits = make_splits(roster, daily, end_days)
    del daily  # The trees only need summary features from this point onward.
    splits["current"].to_csv(run / "data" / "current_features.csv", index=False)
    splits["train"].head(100).to_csv(run / "data" / "training_sample.csv", index=False)
    train(run, splits, seed, jobs, accounts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accounts", type=int, default=DEFAULT_ACCOUNTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--jobs", type=int, default=6, help="CPU workers per model")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="Folder for generated files")
    args = parser.parse_args()
    if args.accounts < 1000 or args.jobs < 1 or args.seed < 0:
        parser.error("Choose at least 1,000 accounts, one or more workers and a nonnegative seed.")
    prepare_and_train(args.run_dir, args.accounts, args.seed, args.jobs)
    score(args.run_dir)
    from report import build_report
    build_report(args.run_dir)
    print(f"Open {args.run_dir.resolve() / 'results' / 'dashboard.html'}", flush=True)


if __name__ == "__main__":
    main()
