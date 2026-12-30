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


def render_dashboard(results, summary, current):
    # Resolve the template on disk so the report also works from another directory.
    template = (ROOT / "dashboard.template.html").read_text(encoding="utf-8")
    winner = summary["winner"]
    test = summary["models"][winner]["test"]
    gap = summary["test_ap_xgboost_minus_random_forest"]
    metric_rows = []
    for key, name in MODEL_NAMES.items():
        val = summary["models"][key]["validation"]
        scores = summary["models"][key]["test"]
        metric_rows.append(f"<tr><th>{escape(name)}</th><td>{val['average_precision']:.4f}</td>"
                           f"<td>{scores['average_precision']:.4f}</td><td>{scores['roc_auc']:.4f}</td>"
                           f"<td>{scores['brier']:.4f}</td><td>{scores['precision']:.1%}</td>"
                           f"<td>{scores['recall']:.1%}</td></tr>")
    fields = {
        "date": current.reference_date.iloc[0], "count": f"{len(current):,}",
        "winner": MODEL_NAMES[winner], "base_rate": f"{test['prevalence']:.2%}",
        "n_test": f"{test['rows']:,}", "events": f"{test['events']:,}",
        "metrics": "".join(metric_rows), "flagged": f"{int(current.flagged.sum()):,}",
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
