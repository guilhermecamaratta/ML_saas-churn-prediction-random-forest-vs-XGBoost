"""Measure ranking, probability quality and alert performance on separate time blocks."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, average_precision_score, brier_score_loss, confusion_matrix,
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


def calibration_by_decile(labels, risk):
    """Compare average predicted risk with the observed churn rate in ten equal-sized groups."""
    order = np.argsort(risk, kind="stable")
    labels, risk = np.asarray(labels)[order], np.asarray(risk)[order]
    return [{"rows": len(part), "mean_risk": float(risk[part].mean()), "churn_rate": float(labels[part].mean())}
            for part in np.array_split(np.arange(len(risk)), 10)]


def weighted_average_precision(labels, risk):
    """Return a function of row weights. Sorting once makes thousands of resamples practical."""
    labels, risk = np.asarray(labels, dtype=np.float64), np.asarray(risk)
    order = np.argsort(-risk, kind="stable")
    positive, ranked = labels[order], risk[order]
    # Tied scores enter the ranked list together, as in scikit-learn.
    last = np.r_[np.flatnonzero(np.diff(ranked)), len(ranked) - 1]

    def average_precision(weights):
        w = np.asarray(weights, dtype=np.float64)[order]
        hits, seen = np.cumsum(w * positive)[last], np.cumsum(w)[last]
        return float(np.sum(np.diff(hits, prepend=0) * hits / np.maximum(seen, 1e-15)) / hits[-1])
    return average_precision


def compare_average_precision(rows, first, second, seed, resamples=1000):
    """Bootstrap the paired AP difference (first minus second), resampling whole accounts.

    An account can appear on several dates. Drawing accounts keeps its related rows together.
    The interval covers sampling of test accounts, not refitting or a different simulation.
    """
    codes, accounts = pd.factorize(rows["account_id"])
    ap_first = weighted_average_precision(rows["churn_30d"], first)
    ap_second = weighted_average_precision(rows["churn_30d"], second)
    rng, count = np.random.default_rng(seed), len(accounts)
    differences = []
    for _ in range(resamples):
        weights = np.bincount(rng.integers(0, count, count), minlength=count)[codes]
        differences.append(ap_first(weights) - ap_second(weights))
    everyone = np.ones(len(rows))
    low, high = np.percentile(differences, [2.5, 97.5])
    return {"difference": ap_first(everyone) - ap_second(everyone),
            "ci_95": [float(low), float(high)], "resamples": resamples, "resampled_unit": "account"}


def outreach_by_date(rows, risk, k=100):
    """Score a separate outreach list per date; break tied risks by account ID."""
    result = []
    for day, group in rows.assign(risk=risk).groupby("reference_date"):
        ranked = group.sort_values(["risk", "account_id"], ascending=[False, True]).churn_30d.to_numpy()
        top = ranked[:k]
        positions = np.arange(1, len(top) + 1)
        events = int(ranked.sum())
        hits = int(top.sum())
        discounts = 1 / np.log2(positions + 1)
        ideal_hits = min(events, len(top))
        positive_positions = np.flatnonzero(ranked)
        # A hit at rank j contributes the precision of the first j reviews.
        precision_at_hits = (top.cumsum() / positions)[top == 1]
        result.append({
            "date": day, "accounts": len(top), "observed_churns": hits,
            "precision": float(top.mean()),
            "lift": float(top.mean() / ranked.mean()) if events else None,
            "recall": hits / events if events else 0.0,
            "ap_at_k": float(precision_at_hits.sum() / ideal_hits) if events else 0.0,
            "ndcg_at_k": float(top @ discounts / discounts[:ideal_hits].sum()) if events else 0.0,
            "reciprocal_rank": float(1 / (positive_positions[0] + 1)) if events else 0.0,
        })
    return result


def pr_auc(labels, risk):
    precision, recall, _ = precision_recall_curve(labels, risk)
    return float(auc(recall, precision))


def metrics(rows, risk, threshold):
    labels = rows["churn_30d"]
    tn, fp, fn, tp = confusion_matrix(labels, risk >= threshold, labels=[0, 1]).ravel()
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    # Brier needs a reference: always predicting the block's churn rate scores rate * (1 - rate).
    rate = float(labels.mean())
    return {"rows": len(rows), "events": int(labels.sum()), "prevalence": rate, "mean_risk": float(np.mean(risk)),
            "average_precision": float(average_precision_score(labels, risk)),
            "roc_auc": float(roc_auc_score(labels, risk)), "brier": float(brier_score_loss(labels, risk)),
            "brier_constant_forecast": rate * (1 - rate),
            "log_loss": float(log_loss(labels, risk)), "threshold": threshold,
            "precision": float(p), "recall": float(r), "f1": float(2 * p * r / max(p + r, 1e-15)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "pr_auc": pr_auc(labels, risk), "top_100_by_date": outreach_by_date(rows, risk),
            "calibration_by_decile": calibration_by_decile(labels, risk)}
