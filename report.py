"""Build a local HTML dashboard, test plots and an illustrated walkthrough of each model."""
import argparse
import json
from html import escape
from pathlib import Path

import joblib
import pandas as pd

from network_animation import draw_network, trace_network
from settings import DEFAULT_RUN, MODEL_NAMES, ROOT, TARGET
from tree_traces import trace_models
from visuals import calibration_plot, draw_animation, model_comparison_plot, precision_recall_plot

MEASURES = [
    ("Precision", "precision", ".1%", "Of the customers we flagged, how many really left? Higher means fewer false alarms."),
    ("Recall", "recall", ".1%", "Of the customers who really left, how many did we flag? Higher means fewer missed cancellations."),
    ("F1", "f1", ".3f", "One score from 0 to 1 that is only high when precision and recall are both high."),
    ("AP (precision–recall curve)", "average_precision", ".3f", "Go down the list from highest to lowest risk. How precise do the alerts stay while we find more of the customers who left? Random ordering scores about the churn rate; 1 is perfect."),
    ("ROC AUC", "roc_auc", ".3f", "Pick one customer who left and one who stayed. How often does the model give the higher risk to the one who left? 0.5 is a coin flip."),
    ("Log loss", "log_loss", ".3f", "How bad were the probabilities? Being confident and wrong costs the most. Lower is better."),
    ("Brier score", "brier", ".3f", "Average squared distance between the predicted probability and what happened (1 left, 0 stayed). Lower is better."),
    ("Accuracy", "accuracy", ".1%", "How many decisions were right, counting those who stayed? It looks high because most customers stay."),
    ("Alert cutoff", "threshold", ".1%", "Risk at which a customer is flagged. Chosen on validation to maximize F1."),
]
OUTCOMES = [
    ("True positives (TP)", "tp", "Flagged, and left."),
    ("False positives (FP)", "fp", "Flagged, but stayed: a false alarm."),
    ("False negatives (FN)", "fn", "Not flagged, but left: a missed cancellation."),
    ("True negatives (TN)", "tn", "Not flagged, and stayed."),
]


def metric_rows(summary):
    for label, key, style, meaning in MEASURES:
        yield (label, *(format(summary["models"][m]["test"][key], style) for m in MODEL_NAMES), meaning)


def confusion_rows(summary):
    for label, key, meaning in OUTCOMES:
        yield (label, *(str(summary["models"][m]["test"]["confusion_matrix"][key]) for m in MODEL_NAMES), meaning)


def html_table(first, rows):
    head = "".join(f'<th scope="col">{escape(name)}</th>' for name in (first, *MODEL_NAMES.values(), "How to read it"))
    body = "".join(f'<tr><th scope="row">{escape(row[0])}</th>' + "".join(f"<td>{escape(v)}</td>" for v in row[1:]) + "</tr>"
                   for row in rows)
    return f'<div class="scroll"><table class="metric-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def render_dashboard(results, summary, predictions):
    # Resolve the template on disk so the report also works from another directory.
    template = (ROOT / "dashboard.template.html").read_text(encoding="utf-8")
    winner = summary["winner"]
    test = summary["models"][winner]["test"]
    listed = predictions.rename(columns={"Seconds of Use": "seconds", "Complains": "complained", TARGET: "churned"})
    listed = listed[["customer_id", *(f"{key}_risk" for key in MODEL_NAMES), "seconds", "complained", "flagged", "churned"]]
    fields = {
        "winner": MODEL_NAMES[winner], "n_test": str(test["rows"]), "events": str(test["events"]),
        "base_rate": f"{test['churn_rate']:.1%}", "stay_accuracy": f"{1 - test['churn_rate']:.1%}",
        "precision": f"{test['precision']:.1%}", "recall": f"{test['recall']:.1%}",
        "brier_reference": f"{test['brier_constant_forecast']:.3f}",
        "metrics": html_table("Test metric or setting", metric_rows(summary)),
        "confusion": html_table("Outcome", confusion_rows(summary)),
        "rows": listed.to_json(orient="records").replace("<", r"\u003c"),
    }
    for key, value in fields.items():
        template = template.replace("{{" + key + "}}", value)
    (results / "dashboard.html").write_text(template, encoding="utf-8")


def build_report(run):
    results = run / "results"
    visuals = results / "visuals"
    visuals.mkdir(exist_ok=True)
    summary = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(results / "test_predictions.csv")
    model_comparison_plot(summary, visuals / "model_comparison.png")
    precision_recall_plot(predictions, summary, visuals / "precision_recall.png")
    calibration_plot(summary, visuals / "calibration.png")
    # Follow a customer the forest is unsure about, so its trees disagree. The outcome plays no part.
    row = predictions.loc[[(predictions.random_forest_risk - .6).abs().idxmin()]]
    customer = row.customer_id.iloc[0]
    saved = joblib.load(run / "models" / "fitted.joblib")
    traces = trace_models(saved, row)
    for key, trace in traces.items():
        draw_animation(key, trace, customer, visuals)
        del trace["layouts"]  # Only the drawing needs the tree shapes.
    network = trace_network(saved["models"]["mlp"], row)
    draw_network(network, customer, bool(row[TARGET].iloc[0]), visuals)
    del network["links"]  # Thousands of products that only the drawing needs.
    traces["mlp"] = network
    (visuals / "customer_trace.json").write_text(
        json.dumps({"customer_id": customer, "models": traces}, indent=2), encoding="utf-8")
    render_dashboard(results, summary, predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    build_report(parser.parse_args().run_dir)
