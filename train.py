"""Fit, calibrate and compare the models, then save everything needed for scoring."""
import json
import time

import joblib
import pandas as pd

from evaluation import calibrate, choose_threshold, compare_average_precision, fit_calibration, metrics
from features import METADATA
from models import make_models
from settings import MODEL_NAMES


def train(run, splits, seed, jobs, count):
    results, saved = run / "results", run / "models"
    for folder in (results, saved):
        folder.mkdir(parents=True, exist_ok=True)
    columns = [c for c in splits["train"].columns if c not in METADATA]
    summary = {"accounts_simulated": count, "seed": seed, "features": columns,
               "split_dates": {}, "split_rows": {}, "models": {}}
    for name, rows in splits.items():
        summary["split_dates"][name] = sorted(rows.reference_date.unique().tolist())
        summary["split_rows"][name] = len(rows)
        if name != "current" and rows.churn_30d.nunique() != 2:
            raise ValueError(f"The {name} split needs both outcomes. Try a larger population.")

    # Store both candidates' test probabilities beside the same observed outcomes.
    test = splits["test"]
    comparison = test[["account_id", "reference_date", "churn_30d"]].copy()
    calibration, validation = splits["calibration"], splits["validation"]
    candidates = make_models(seed, jobs)
    validation_ap = {}
    bundles = {}
    for key, estimator in candidates.items():
        print(f"Training {MODEL_NAMES[key]}...", flush=True)
        start = time.perf_counter()
        estimator.fit(splits["train"][columns], splits["train"].churn_30d)
        elapsed = time.perf_counter() - start
        # predict_proba returns [no churn, churn]. Column 1 is the positive class.
        raw = estimator.predict_proba(calibration[columns])[:, 1]
        calibrator = fit_calibration(raw, calibration.churn_30d)
        risk = calibrate(calibrator, estimator.predict_proba(validation[columns])[:, 1])
        threshold = choose_threshold(validation.churn_30d, risk)
        validation_metrics = metrics(validation, risk, threshold)
        validation_ap[key] = validation_metrics["average_precision"]
        bundles[key] = {"estimator": estimator, "calibrator": calibrator,
                        "features": columns, "threshold": threshold}
        summary["models"][key] = {"fit_seconds": round(elapsed, 3), "validation": validation_metrics}

    # Freeze the selection before measuring either candidate on the test dates.
    winner = max(validation_ap, key=validation_ap.get)
    for key, bundle in bundles.items():
        raw = bundle["estimator"].predict_proba(test[columns])[:, 1]
        risk = calibrate(bundle["calibrator"], raw)
        comparison[f"{key}_risk"] = risk
        summary["models"][key]["test"] = metrics(test, risk, bundle["threshold"])
    summary["winner"] = winner
    summary["test_ap_xgboost_minus_random_forest"] = compare_average_precision(
        test, comparison["xgboost_risk"], comparison["random_forest_risk"], seed)
    pd.DataFrame(comparison).to_csv(results / "test_predictions.csv", index=False, float_format="%.10g")
    joblib.dump({"winner": winner, "models": bundles}, saved / "fitted.joblib", compress=3)
    (results / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
