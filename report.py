"""Build a local HTML dashboard, scientific plot and illustrated model walkthroughs."""
import argparse
import json
from html import escape
from pathlib import Path

import joblib
import pandas as pd

from evaluation import outreach_by_date, pr_auc
from settings import DEFAULT_RUN, MODEL_NAMES, ROOT
from tree_traces import trace_models
from visuals import calibration_plot, draw_animation, precision_recall_plot


def comparison_rows(summary):
    """One row per metric, with both models evaluated on the same test dates."""
    measures = [
        ("Precision", "precision", ".2%", "Of the accounts we flagged, how many cancelled within 30 days? Higher means fewer false alarms per alert."),
        ("Recall (sensitivity)", "recall", ".2%", "Of the accounts that actually cancelled, how many did we flag? Higher means fewer missed cancellations."),
        ("F1 score", "f1", ".4f", "The harmonic mean of precision and recall gives one score from 0 to 1. A low value for either pulls the score down. Higher is better."),
        ("Specificity", "specificity", ".2%", "Of the accounts that stayed, how many did we correctly leave off the alert list? Higher is better."),
        ("Accuracy", "accuracy", ".2%", "How often was the alert or no-alert decision correct, counting renewals as well as cancellations? Higher is better."),
        ("Average precision (AP)", "average_precision", ".4f", "As we move down the risk list and find more cancellations, how precise are the alerts along the way? Higher means better prioritization across cutoffs."),
        ("PR-AUC (trapezoidal)", "pr_auc", ".4f", "Area under the precision–recall curve, joining adjacent points with straight lines. It shows how well alerts concentrate rare cancellations as the cutoff changes. Higher is better. AP above uses steps instead."),
        ("ROC-AUC", "roc_auc", ".4f", "Pick one account that cancelled and one that stayed. How often did the model rank the cancellation higher? A tie counts as half. A random ranking scores 0.5."),
        ("Brier score", "brier", ".5f", "How close were the predicted probabilities to the actual outcomes, coded as 1 for churn and 0 for staying? It averages the squared errors. Lower is better."),
        ("Log loss", "log_loss", ".5f", "How much probability did the model give the outcome that actually happened? Confident mistakes cost the most. Lower is better."),
        ("Calibration gap (ECE, 10 groups)", "ece", ".2%", "Group accounts by predicted risk. In each group, compare the average forecast with the share that cancelled. Average the absolute gaps, weighted by group size. Closer to zero is better; 1% means a one-percentage-point gap on average."),
        ("Alert cutoff", "threshold", ".2%", "The minimum predicted risk that triggers an alert. Each model's cutoff was chosen on validation data to maximize F1."),
    ]
    scores_by_model = []
    for key in MODEL_NAMES:
        scores = summary["models"][key]["test"].copy()
        counts = scores["confusion_matrix"]
        scores["accuracy"] = (counts["tp"] + counts["tn"]) / scores["rows"]
        scores["specificity"] = counts["tn"] / (counts["tn"] + counts["fp"])
        scores["ece"] = sum(g["rows"] * abs(g["mean_risk"] - g["churn_rate"])
                            for g in scores["calibration_by_decile"]) / scores["rows"]
        scores_by_model.append(scores)
    for label, key, number_format, explanation in measures:
        yield (label, *(format(scores[key], number_format) for scores in scores_by_model), explanation)


def confusion_rows(summary):
    outcomes = [
        ("True positives (TP)", "tp", "Alert sent; the subscription cancelled within 30 days."),
        ("False positives (FP)", "fp", "Alert sent; the subscription stayed active through the next 30 days."),
        ("False negatives (FN)", "fn", "No alert; the subscription cancelled. These are missed cancellations."),
        ("True negatives (TN)", "tn", "No alert; the subscription stayed active through the next 30 days."),
    ]
    for label, key, meaning in outcomes:
        yield (label, *(f"{summary['models'][m]['test']['confusion_matrix'][key]:,}" for m in MODEL_NAMES), meaning)


def ranking_rows(summary):
    measures = [
        ("Precision@100", "precision", ".2%", "Of the first 100 accounts reviewed, what share cancelled?"),
        ("Recall@100", "recall", ".2%", "Of all accounts that cancelled that month, what share did those first 100 reviews find?"),
        ("MAP@100", "ap_at_k", ".4f", "Rewards finding several cancellations early. At each hit in the first 100, count the fraction of reviews so far that were hits. Sum those fractions and divide by the most hits possible in 100 reviews, then average across dates."),
        ("NDCG@100", "ndcg_at_k", ".4f", "Gives more credit for a cancellation near the top. A score of 1 means the first 100 are ordered as well as possible given the actual outcomes."),
        ("MRR (mean reciprocal rank)", "reciprocal_rank", ".4f", "How soon does the first cancellation appear in the full list? First place earns 1, second earns 1/2, third earns 1/3. Average those scores across dates."),
    ]
    for label, key, fmt, meaning in measures:
        values = []
        for model in MODEL_NAMES:
            dates = summary["models"][model]["test"]["top_100_by_date"]
            values.append(format(sum(day[key] for day in dates) / len(dates), fmt))
        yield (label, *values, meaning)


REGRESSION_ROWS = [
    ("MAE (mean absolute error)", "N/A", "N/A", "Average size of a miss in the target's units. A $20 MAE for lost revenue means predictions were off by $20 on average. Lower is better."),
    ("MSE (mean squared error)", "N/A", "N/A", "Square each miss before averaging. A miss of $20 costs four times as much as a miss of $10. For revenue the result is in squared dollars. Lower is better."),
    ("RMSE (root mean squared error)", "N/A", "N/A", "Take the square root of MSE to return to dollars or days. Large misses still carry extra weight. Lower is better."),
    ("MAPE (mean absolute percentage error)", "N/A", "N/A", "Average the absolute miss as a percentage of the actual amount. A zero actual value makes the percentage undefined, and a near-zero value can dominate the result. Lower is better."),
    ("R² (coefficient of determination)", "N/A", "N/A", "How much variation does the forecast explain? 1 is perfect, 0 matches always predicting the mean, and a negative score is worse than that baseline."),
]


def html_rows(rows):
    return "".join(f'<tr><th scope="row">{escape(label)}</th><td>{forest}</td><td>{boost}</td>'
                   f'<td>{escape(meaning)}</td></tr>' for label, forest, boost, meaning in rows)


def render_dashboard(results, summary, current):
    # Resolve the template on disk so the report also works from another directory.
    template = (ROOT / "dashboard.template.html").read_text(encoding="utf-8")
    winner = summary["winner"]
    test = summary["models"][winner]["test"]
    gap = summary["test_ap_xgboost_minus_random_forest"]
    fields = {
        "date": current.reference_date.iloc[0], "count": f"{len(current):,}",
        "winner": MODEL_NAMES[winner], "base_rate": f"{test['prevalence']:.2%}",
        "n_test": f"{test['rows']:,}", "events": f"{test['events']:,}",
        "metrics": html_rows(comparison_rows(summary)),
        "confusion": html_rows(confusion_rows(summary)), "ranking": html_rows(ranking_rows(summary)),
        "regression": html_rows(REGRESSION_ROWS), "flagged": f"{int(current.flagged.sum()):,}",
        "renewal_accuracy": f"{1 - test['prevalence']:.2%}",
        "forest_val_ap": f"{summary['models']['random_forest']['validation']['average_precision']:.4f}",
        "boost_val_ap": f"{summary['models']['xgboost']['validation']['average_precision']:.4f}",
        "brier_reference": f"{test['brier_constant_forecast']:.4f}",
        "gap": f"{gap['difference']:+.4f}", "gap_low": f"{gap['ci_95'][0]:+.4f}", "gap_high": f"{gap['ci_95'][1]:+.4f}", "sample_size": str(min(len(current), 300)),
        "rows": current.head(300).to_json(orient="records").replace("<", r"\u003c"),
    }
    for key, value in fields.items():
        template = template.replace("{{" + key + "}}", value)
    (results / "dashboard.html").write_text(template, encoding="utf-8")


def build_report(run):
    results = run / "results"
    visuals = results / "visuals"
    visuals.mkdir(exist_ok=True)
    summary = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    test = pd.read_csv(results / "test_predictions.csv")
    # Older runs already contain everything required in their saved test predictions.
    for key, model in summary["models"].items():
        scores = model["test"]
        if "pr_auc" not in scores:
            scores["pr_auc"] = pr_auc(test.churn_30d, test[f"{key}_risk"])
            scores["top_100_by_date"] = outreach_by_date(test, test[f"{key}_risk"])
    current = pd.read_csv(results / "current_predictions.csv")
    precision_recall_plot(test, summary, visuals / "precision_recall.png")
    calibration_plot(summary, visuals / "calibration.png")
    # Follow the highest-ranked account so a reader can find it in the first CSV row.
    account = current.account_id.iloc[0]
    inputs = pd.read_csv(run / "data" / "current_features.csv")
    row = inputs.loc[inputs.account_id == account]
    saved = joblib.load(run / "models" / "fitted.joblib")
    traces = trace_models(saved, row)
    for key, trace in traces.items():
        draw_animation(key, trace, account, row.reference_date.iloc[0], visuals)
        del trace["layouts"]  # Only the drawing needs the tree shapes.
    (visuals / "account_trace.json").write_text(
        json.dumps({"account_id": account, "reference_date": row.reference_date.iloc[0],
                    "models": traces}, indent=2), encoding="utf-8")
    render_dashboard(results, summary, current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    build_report(parser.parse_args().run_dir)
