"""Build a local HTML dashboard, scientific plot and illustrated model walkthroughs."""
import argparse
import json
from html import escape
from pathlib import Path

import joblib
import pandas as pd

from settings import DEFAULT_RUN, MODEL_NAMES, ROOT
from tree_traces import trace_models
from visuals import calibration_plot, draw_animation, precision_recall_plot


def comparison_rows(summary):
    """One row per metric, with both models evaluated on the same test dates."""
    measures = [
        ("Precision", "precision", ".2%", "Of the accounts we flagged, how many cancelled within 30 days? Higher means fewer false alarms per alert."),
        ("Recall", "recall", ".2%", "Of the accounts that actually cancelled, how many did we flag? Higher means fewer missed cancellations."),
        ("F1 score", "f1", ".4f", "Combines precision and recall into one score from 0 to 1. A low value for either pulls the score down. Higher is better."),
        ("Specificity", "specificity", ".2%", "Of the accounts that stayed, how many did we correctly leave off the alert list? Higher is better."),
        ("Accuracy", "accuracy", ".2%", "How often was the alert or no-alert decision correct, counting renewals as well as cancellations? Higher is better."),
        ("Average precision (AP)", "average_precision", ".4f", "As we move down the risk list and find more cancellations, how precise are the alerts along the way? Higher means better prioritization across cutoffs."),
        ("ROC AUC", "roc_auc", ".4f", "Pick one account that cancelled and one that stayed. How often did the model rank the cancellation higher? A tie counts as half. A random ranking scores 0.5."),
        ("Brier score", "brier", ".5f", "How close were the predicted probabilities to the actual outcomes, coded as 1 for churn and 0 for staying? It averages the squared errors. Lower is better."),
        ("Log loss", "log_loss", ".5f", "How much probability did the model give the outcome that actually happened? Confident mistakes cost the most. Lower is better."),
        ("Alert cutoff", "threshold", ".2%", "The minimum predicted risk that triggers an alert. Each model's cutoff was chosen on validation data to maximize F1."),
    ]
    scores_by_model = []
    for key in MODEL_NAMES:
        scores = summary["models"][key]["test"].copy()
        counts = scores["confusion_matrix"]
        scores["accuracy"] = (counts["tp"] + counts["tn"]) / scores["rows"]
        scores["specificity"] = counts["tn"] / (counts["tn"] + counts["fp"])
        scores_by_model.append(scores)
    for label, key, number_format, explanation in measures:
        yield (label, *(format(scores[key], number_format) for scores in scores_by_model), explanation)


def render_dashboard(results, summary, current):
    # Resolve the template on disk so the report also works from another directory.
    template = (ROOT / "dashboard.template.html").read_text(encoding="utf-8")
    winner = summary["winner"]
    test = summary["models"][winner]["test"]
    gap = summary["test_ap_xgboost_minus_random_forest"]
    metric_rows = []
    for label, forest, boost, explanation in comparison_rows(summary):
        metric_rows.append(f'<tr><th scope="row">{escape(label)}</th><td>{forest}</td><td>{boost}</td>'
                           f'<td>{escape(explanation)}</td></tr>')
    fields = {
        "date": current.reference_date.iloc[0], "count": f"{len(current):,}",
        "winner": MODEL_NAMES[winner], "base_rate": f"{test['prevalence']:.2%}",
        "n_test": f"{test['rows']:,}", "events": f"{test['events']:,}",
        "metrics": "".join(metric_rows), "flagged": f"{int(current.flagged.sum()):,}",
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
