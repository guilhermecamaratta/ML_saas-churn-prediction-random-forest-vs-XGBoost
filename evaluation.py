"""Measure ranking, probability quality and alert performance on separate time blocks."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             log_loss, precision_recall_curve, roc_auc_score)


def log_odds(probabilities):
    # Avoid infinite log-odds for a completely pure leaf.
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibration(raw, labels):
    # Learn the slope and intercept on later, labeled rows that did not train the trees.
    return LogisticRegression(C=1e6).fit(log_odds(raw), labels)


def calibrate(calibrator, raw):
    return calibrator.predict_proba(log_odds(raw))[:, 1]


def choose_threshold(labels, risk):
    # Sweep validation cutoffs and maximize F1 (the harmonic mean of precision and recall).
    precision, recall, thresholds = precision_recall_curve(labels, risk)
    p, r = precision[:-1], recall[:-1]  # The last PR point has no threshold.
    f1 = 2 * p * r / np.maximum(p + r, 1e-15)
    return float(thresholds[np.argmax(f1)])


def metrics(rows, risk, threshold):
    labels = rows["churn_30d"]
    tn, fp, fn, tp = confusion_matrix(labels, risk >= threshold, labels=[0, 1]).ravel()
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    top_by_date = []
    for day, group in rows.assign(risk=risk).groupby("reference_date"):
        # Break tied scores by ID so the outreach list can be reproduced.
        top = group.sort_values(["risk", "account_id"], ascending=[False, True]).head(100)
        top_by_date.append({"date": day, "accounts": len(top), "observed_churns": int(top.churn_30d.sum()),
                            "precision": float(top.churn_30d.mean()),
                            "lift": float(top.churn_30d.mean() / group.churn_30d.mean())})
    return {"rows": len(rows), "events": int(labels.sum()), "prevalence": float(labels.mean()),
            "average_precision": float(average_precision_score(labels, risk)),
            "roc_auc": float(roc_auc_score(labels, risk)), "brier": float(brier_score_loss(labels, risk)),
            "log_loss": float(log_loss(labels, risk)), "threshold": threshold,
            "precision": float(p), "recall": float(r), "f1": float(2 * p * r / max(p + r, 1e-15)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "top_100_by_date": top_by_date}
