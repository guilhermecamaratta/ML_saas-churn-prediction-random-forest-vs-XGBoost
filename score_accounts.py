"""Score an English feature table with the saved models. This stage requires no retraining."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from evaluation import calibrate
from settings import DEFAULT_RUN, MODEL_NAMES


def score(run):
    # Only load bundles produced by this project or another trusted source.
    saved = joblib.load(run / "models" / "fitted.joblib")
    current = pd.read_csv(run / "data" / "current_features.csv")
    predictions = current[["account_id", "reference_date", "monthly_price_usd",
                           "active_days_30d", "days_since_use_capped_90"]].copy()
    for key, bundle in saved["models"].items():
        # This is the inference step: evaluate each active account using the learned trees.
        raw = bundle["estimator"].predict_proba(current[bundle["features"]])[:, 1]
        predictions[f"{key}_risk"] = calibrate(bundle["calibrator"], raw)
    winner = saved["winner"]
    predictions["selected_model"] = MODEL_NAMES[winner]
    predictions["churn_risk_30d"] = predictions[f"{winner}_risk"]
    predictions["flagged"] = predictions.churn_risk_30d >= saved["models"][winner]["threshold"]
    predictions = predictions.sort_values(["churn_risk_30d", "account_id"], ascending=[False, True])
    predictions.to_csv(run / "results" / "current_predictions.csv", index=False, float_format="%.10g")
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    score(parser.parse_args().run_dir)
