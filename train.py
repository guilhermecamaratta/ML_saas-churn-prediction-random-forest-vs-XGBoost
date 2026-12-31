"""Choose settings, model and cutoffs on validation. Only then open the test partition."""
import json

import joblib

from evaluation import bootstrap, choose_threshold, metrics
from models import candidates, make_model
from settings import FEATURES, MODEL_NAMES, SOURCE_SHA256, SOURCE_URL, TARGET
from sklearn.metrics import average_precision_score


def predict(model, rows):
    # predict_proba returns [stays, churns]. Column 1 is the probability of churn.
    return model.predict_proba(rows[FEATURES])[:, 1].astype(float)


def fit_and_select(train_rows, validation, seed, jobs, log=print):
    """Pick each family's settings by validation AP, then its cutoff by validation F1."""
    bundles, report = {}, {}
    for key, name in MODEL_NAMES.items():
        log(f"Choosing settings for {name}...")
        trials = []
        for options in candidates(key):
            model = make_model(key, options, seed, jobs).fit(train_rows[FEATURES], train_rows[TARGET])
            risk = predict(model, validation)
            trials.append((average_precision_score(validation[TARGET], risk), options, model, risk))
        _, options, model, risk = max(trials, key=lambda trial: trial[0])  # The first one wins a tie.
        threshold = choose_threshold(validation[TARGET], risk)
        bundles[key] = {"estimator": model, "features": FEATURES, "threshold": threshold}
        report[key] = {"settings": options, "validation": metrics(validation[TARGET], risk, threshold),
                       "settings_tried": [{**o, "validation_average_precision": float(ap)} for ap, o, _, _ in trials]}
    winner = max(report, key=lambda key: report[key]["validation"]["average_precision"])
    return bundles, report, winner


def train(run, rows, names, seed, jobs):
    results, saved = run / "results", run / "models"
    for folder in (results, saved):
        folder.mkdir(parents=True, exist_ok=True)
    parts = {name: rows[names == name] for name in ("train", "validation", "test")}
    bundles, report, winner = fit_and_select(parts["train"], parts["validation"], seed, jobs)

    # Everything is frozen from here on.
    test = parts["test"]
    risks = {key: predict(bundle["estimator"], test) for key, bundle in bundles.items()}
    thresholds = {key: bundle["threshold"] for key, bundle in bundles.items()}
    intervals, gaps = bootstrap(test[TARGET], test.profile_id, risks, thresholds, winner, seed)
    for key, risk in risks.items():
        report[key]["test"] = {**metrics(test[TARGET], risk, thresholds[key]), "ci_95": intervals[key]}
    summary = {"source": SOURCE_URL, "source_sha256": SOURCE_SHA256, "seed": seed, "features": FEATURES,
               "observation": "months 1-9", "outcome": "end of month 12", "winner": winner,
               "splits": {name: {"rows": len(part), "profiles": int(part.profile_id.nunique()),
                                 "churners": int(part[TARGET].sum())} for name, part in parts.items()},
               "models": report, "test_ap_lead_of_winner_ci_95": gaps}

    predictions = test.copy()
    for key, risk in risks.items():
        predictions[f"{key}_risk"] = risk
    predictions["selected_model"] = MODEL_NAMES[winner]
    predictions["flagged"] = risks[winner] >= thresholds[winner]
    predictions = predictions.sort_values([f"{winner}_risk", "customer_id"], ascending=[False, True])
    predictions.to_csv(results / "test_predictions.csv", index=False, float_format="%.10g")
    rows[["customer_id", "profile_id", TARGET]].assign(split=names).to_csv(results / "splits.csv", index=False)
    joblib.dump({"winner": winner, "models": bundles}, saved / "fitted.joblib", compress=3)
    (results / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
