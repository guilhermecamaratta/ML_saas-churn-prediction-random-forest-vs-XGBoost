"""Measure ranking, probability quality and alert decisions on held-out customers."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, log_loss,
                             precision_recall_curve, roc_auc_score)


def choose_threshold(labels, risk):
    # Sweep validation cutoffs and maximize F1 (the harmonic mean of precision and recall).
    precision, recall, thresholds = precision_recall_curve(labels, risk)
    p, r = precision[:-1], recall[:-1]  # The last PR point has no threshold.
    f1 = 2 * p * r / np.maximum(p + r, 1e-15)
    return float(thresholds[np.argmax(f1)])


def risk_groups(labels, risk):
    """Compare average predicted risk with the observed churn rate in ten equal-sized groups."""
    order = np.argsort(risk, kind="stable")
    labels, risk = np.asarray(labels)[order], np.asarray(risk)[order]
    return [{"rows": len(part), "mean_risk": float(risk[part].mean()), "churn_rate": float(labels[part].mean())}
            for part in np.array_split(np.arange(len(risk)), 10)]


def metrics(labels, risk, threshold):
    labels, risk = np.asarray(labels), np.asarray(risk, dtype=float)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, risk >= threshold, labels=[0, 1]).ravel())
    rate = float(labels.mean())
    return {"rows": len(labels), "events": int(labels.sum()), "churn_rate": rate, "threshold": float(threshold),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "average_precision": float(average_precision_score(labels, risk)),
            "roc_auc": float(roc_auc_score(labels, risk)), "log_loss": float(log_loss(labels, risk)),
            "brier": float(brier_score_loss(labels, risk)),
            "brier_constant_forecast": rate * (1 - rate),  # Always predicting the churn rate.
            "accuracy": (tp + tn) / len(labels),
            "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "risk_groups": risk_groups(labels, risk)}


def bootstrap(labels, profiles, risks, thresholds, winner, seed, resamples=1000):
    """95% intervals from redrawing whole profiles, since identical rows are not independent.

    They cover which customers landed in the test, not a new split or refitted models.
    """
    labels = np.asarray(labels)
    codes, unique = pd.factorize(np.asarray(profiles))
    rng, draws = np.random.default_rng(seed), {key: [] for key in risks}
    while len(draws[winner]) < resamples:
        weight = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[codes]
        if weight[labels == 1].sum() == 0:
            continue
        for key, risk in risks.items():
            alert = np.asarray(risk) >= thresholds[key]
            hits = weight[alert & (labels == 1)].sum()
            precision, recall = hits / max(weight[alert].sum(), 1), hits / weight[labels == 1].sum()
            draws[key].append((precision, recall, 2 * precision * recall / max(precision + recall, 1e-15),
                               average_precision_score(labels, risk, sample_weight=weight)))
    draws = {key: np.array(values) for key, values in draws.items()}

    def interval(values):
        return [float(v) for v in np.percentile(values, [2.5, 97.5])]
    names = ("precision", "recall", "f1", "average_precision")
    return ({key: {n: interval(v[:, i]) for i, n in enumerate(names)} for key, v in draws.items()},
            {key: interval(draws[winner][:, 3] - v[:, 3]) for key, v in draws.items() if key != winner})
