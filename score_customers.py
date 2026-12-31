"""Score customers from a CSV that has the nine inputs, using the saved models. No retraining."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from settings import DEFAULT_RUN, FEATURES, MODEL_NAMES
from train import predict


def score(run, table):
    # Only load bundles produced by this project or another trusted source.
    saved = joblib.load(run / "models" / "fitted.joblib")
    rows = table.rename(columns=lambda name: " ".join(name.split()))
    missing = [name for name in FEATURES if name not in rows]
    if missing or rows[FEATURES].isna().any().any():
        raise ValueError(f"Every input needs a value. Missing columns: {missing}")
    for key, bundle in saved["models"].items():
        rows[f"{key}_risk"] = predict(bundle["estimator"], rows)
    winner = saved["winner"]
    rows["selected_model"] = MODEL_NAMES[winner]
    rows["churn_risk"] = rows[f"{winner}_risk"]
    rows["flagged"] = rows.churn_risk >= saved["models"][winner]["threshold"]
    return rows.sort_values("churn_risk", ascending=False, kind="stable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV with one aggregated row per customer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    score(args.run_dir, pd.read_csv(args.input)).to_csv(args.output, index=False, float_format="%.10g")
