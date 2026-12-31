"""Small, deterministic checks for the rules that could change a result. No download needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import models
from data import clean, split
from evaluation import bootstrap, choose_threshold, metrics
from models import make_model
from network_animation import places, trace_network
from score_customers import score
from settings import FEATURES, ROOT, TARGET
from train import predict, train
from tree_traces import DRAWN_DEPTH, trace_models

SMALL = {"random_forest": {"max_depth": [4], "min_samples_leaf": [1, 5]},
         "xgboost": {"max_depth": [3], "n_estimators": [20]},
         "mlp": {"hidden_layer_sizes": [(8,)], "max_iter": [40]}}


def sample(count=600, seed=1):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({name: rng.integers(0, 40, count) for name in FEATURES})
    table["Complains"] = rng.integers(0, 2, count)
    table[TARGET] = (table["Complains"] * 12 + rng.normal(0, 6, count) - table["Frequency of use"] * .3 > 4).astype(int)
    table = pd.concat([table, table.iloc[:150]], ignore_index=True)  # Repeated customers.
    return table.rename(columns={"Call Failure": "Call  Failure", "Charge Amount": "Charge  Amount"}).assign(Age=30)


class ExperimentRules(unittest.TestCase):
    def test_headers_and_inputs(self):
        rows = clean(sample())
        self.assertEqual(list(rows.columns), ["customer_id", "profile_id", *FEATURES, TARGET])
        self.assertEqual(len(FEATURES), 9)
        broken = sample()
        broken.loc[0, "Complains"] = np.nan
        with self.assertRaises(ValueError):
            clean(broken)

    def test_identical_profiles_stay_together(self):
        rows = clean(sample())
        names = split(rows, 42)
        self.assertEqual(set(names), {"train", "validation", "test"})
        self.assertTrue((names.groupby(rows.groupby(FEATURES).ngroup()).nunique() == 1).all())
        pd.testing.assert_series_equal(names, split(rows, 42))
        self.assertFalse(names.equals(split(rows, 43)))

    def test_published_split_is_leak_free(self):
        saved = pd.read_csv(ROOT / "showcase" / "splits.csv")
        self.assertEqual((len(saved), saved[TARGET].sum()), (3150, 495))
        self.assertTrue((saved.groupby("profile_id").split.nunique() == 1).all())

    def test_scaler_only_sees_training_rows(self):
        rows = clean(sample())
        part = rows[split(rows, 42) == "train"]
        model = make_model("mlp", {"hidden_layer_sizes": (4,), "max_iter": 5}, 1, 1).fit(part[FEATURES], part[TARGET])
        np.testing.assert_allclose(model[0].mean_, part[FEATURES].mean())
        predict(model, rows)
        np.testing.assert_allclose(model[0].mean_, part[FEATURES].mean())

    def test_cutoff_and_metrics(self):
        labels, risk = np.array([0, 0, 1, 1, 0, 1]), np.array([.1, .4, .35, .8, .2, .9])
        cutoff = choose_threshold(labels, risk)
        self.assertAlmostEqual(f1_score(labels, risk >= cutoff), max(f1_score(labels, risk >= t) for t in risk))
        result = metrics(labels, risk, .5)
        self.assertEqual(result["confusion_matrix"], {"tp": 2, "fp": 0, "fn": 1, "tn": 3})
        self.assertEqual((result["precision"], result["accuracy"]), (1, 5 / 6))
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertAlmostEqual(result["f1"], .8)

    def test_bootstrap_of_equal_models_has_no_gap(self):
        rng = np.random.default_rng(3)
        labels, risk = rng.integers(0, 2, 200), rng.random(200)
        intervals, gaps = bootstrap(labels, np.arange(200) // 2, {"a": risk, "b": risk}, {"a": .5, "b": .5}, "a", 1, 30)
        self.assertEqual(gaps, {"b": [0.0, 0.0]})
        self.assertLess(*intervals["a"]["recall"])

    def test_training_scoring_and_tree_traces(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(models, "GRIDS", SMALL):
            run = Path(folder)
            raw = sample()
            rows = clean(raw)
            names = split(rows, 42)
            summary = train(run, rows, names, 42, 1)
            validation = {k: m["validation"]["average_precision"] for k, m in summary["models"].items()}
            self.assertEqual(summary["winner"], max(validation, key=validation.get))
            self.assertEqual(json.loads((run / "results" / "metrics.json").read_text())["winner"], summary["winner"])
            saved = pd.read_csv(run / "results" / "test_predictions.csv")
            self.assertEqual(set(saved.customer_id), set(rows.customer_id[names == "test"]))
            # Changing test outcomes must not change any choice.
            flipped = rows.copy()
            flipped.loc[names == "test", TARGET] = 1 - flipped.loc[names == "test", TARGET]
            other = train(run / "other", flipped, names, 42, 1)
            for key in summary["models"]:
                for field in ("settings", "validation"):
                    self.assertEqual(summary["models"][key][field], other["models"][key][field])
            scores = score(run, raw)
            self.assertTrue(scores.churn_risk.is_monotonic_decreasing)
            row = saved.iloc[[0]]
            bundles = joblib.load(run / "models" / "fitted.joblib")
            network = trace_network(bundles["models"]["mlp"], row)
            self.assertAlmostEqual(network["running_risks"][-1], row.mlp_risk.iloc[0], places=8)
            self.assertEqual([len(column) for column in places(network)], [len(FEATURES), 8])
            for key, trace in trace_models(bundles, row).items():
                self.assertAlmostEqual(trace["risk"], row[f"{key}_risk"].iloc[0], places=6)
                self.assertAlmostEqual(trace["prefix_risks"][-1], trace["risk"], places=5)
                for path, layout in zip(trace["paths"], trace["layouts"]):
                    node = 1
                    for _, _, operator, _ in path[:DRAWN_DEPTH]:
                        node = 2 * node + (operator in (">", ">="))
                    self.assertIn(node, layout)


if __name__ == "__main__":
    unittest.main()
