"""Repeat the split, selection and test with other seeds to see how much the results move."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from data import clean, download, split
from evaluation import metrics
from settings import DEFAULT_RUN, SEED, TARGET
from train import fit_and_select, predict


def one_seed(task):
    path, seed = task
    rows = clean(pd.read_csv(path))
    names = split(rows, seed)
    train_rows, validation, test = (rows[names == n] for n in ("train", "validation", "test"))
    bundles, _, winner = fit_and_select(train_rows, validation, seed, 1, log=lambda _: None)
    scores = []
    for key, bundle in bundles.items():
        result = metrics(test[TARGET], predict(bundle["estimator"], test), bundle["threshold"])
        scores.append({"seed": seed, "model": key, "selected": key == winner,
                       **{m: result[m] for m in ("precision", "recall", "f1", "average_precision", "roc_auc")}})
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    path = download(args.run_dir / "data")
    with ProcessPoolExecutor(args.workers) as pool:
        scores = pd.DataFrame(sum(pool.map(one_seed, [(path, SEED + i) for i in range(args.seeds)]), []))
    summary = {"seeds": args.seeds, "both_at_least_75": {}, "models": {}}
    for key, part in scores.groupby("model"):
        summary["both_at_least_75"][key] = int(((part.precision >= .75) & (part.recall >= .75)).sum())
        summary["models"][key] = {m: {"mean": part[m].mean(), "min": part[m].min(), "max": part[m].max()}
                                  for m in ("precision", "recall", "f1", "average_precision", "roc_auc")}
    results = args.run_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    scores.to_csv(results / "stability.csv", index=False, float_format="%.6g")
    (results / "stability.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))
