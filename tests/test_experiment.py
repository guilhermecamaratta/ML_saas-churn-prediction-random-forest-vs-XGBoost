"""Small, deterministic checks for the boundaries that could change a forecast."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

from evaluation import calibration_by_decile, compare_average_precision, outreach_by_date, weighted_average_precision
from features import METADATA, churn_labels, snapshot
from settings import CUTOFFS, DAYS, HORIZON
from simulate import simulate
from train import train
from features import make_splits
from score_accounts import score
from tree_traces import DRAWN_DEPTH, trace_models
import joblib


class ForecastRules(unittest.TestCase):
    def test_outcome_boundaries(self):
        np.testing.assert_array_equal(churn_labels(np.array([99, 100, 101, 130, 131, DAYS]), 100),
                                      [0, 0, 1, 1, 0, 0])

    def test_temporal_blocks_are_separated(self):
        blocks = list(CUTOFFS.values())
        for earlier, later in zip(blocks, blocks[1:]):
            self.assertLess(max(earlier) + HORIZON, min(later))
        self.assertLess(max(blocks[-1]) + HORIZON, DAYS)

    def test_cancellations_follow_the_billing_cycle(self):
        with tempfile.TemporaryDirectory() as folder:
            accounts, daily, endings = simulate(Path(folder), 1000, 7)
        ended = endings < DAYS
        age = accounts.tenure_at_start_days.to_numpy() + endings
        self.assertGreater(ended.sum(), 0)
        self.assertTrue((age[ended] % 30 == 0).all())
        days, positions = np.nonzero(daily["failed_payments"])
        self.assertTrue(((accounts.tenure_at_start_days.to_numpy()[positions] + days) % 30 == 0).all())

    def test_average_precision_bootstrap(self):
        rng = np.random.default_rng(3)
        labels, weights = rng.integers(0, 2, 400), rng.integers(0, 4, 400)
        risk = np.round(rng.random(400) + 0.2 * labels, 1)  # Rounding creates tied scores.
        self.assertAlmostEqual(weighted_average_precision(labels, risk)(weights),
                               average_precision_score(labels, risk, sample_weight=weights), places=12)
        rows = pd.DataFrame({"account_id": np.arange(400) // 2, "churn_30d": labels})
        same = compare_average_precision(rows, risk, risk, 1, resamples=20)
        self.assertEqual((same["difference"], same["ci_95"]), (0.0, [0.0, 0.0]))
        better = compare_average_precision(rows, labels + 0.0, risk, 1, resamples=50)
        self.assertGreater(better["ci_95"][0], 0)

    def test_calibration_groups_cover_every_row(self):
        risk = np.linspace(0, 1, 105)
        groups = calibration_by_decile((risk > 0.5).astype(int), risk)
        self.assertEqual(sum(g["rows"] for g in groups), 105)
        self.assertEqual((groups[0]["churn_rate"], groups[-1]["churn_rate"]), (0.0, 1.0))

    def test_outreach_budget_and_first_hit(self):
        rows = pd.DataFrame({"account_id": ["B", "A", "C", "D", "A", "B", "A"],
                             "reference_date": ["one"] * 4 + ["two"] * 2 + ["zero"],
                             "churn_30d": [1, 0, 1, 1, 0, 1, 0]})
        scores = [0.9, 0.9, 0.6, 0.3, 0.8, 0.2, 0.5]
        first, second, empty = outreach_by_date(rows, scores, k=2)
        # A and B tie on day one. ID breaks the tie, so the first hit is second.
        self.assertEqual(first["precision"], 0.5)
        self.assertAlmostEqual(first["recall"], 1 / 3)
        self.assertEqual(first["ap_at_k"], 0.25)
        self.assertAlmostEqual(first["ndcg_at_k"], 1 / (1 + np.log2(3)))
        self.assertEqual(first["reciprocal_rank"], 0.5)
        self.assertEqual(second["ap_at_k"], 0.5)  # Only one cancellation was possible.
        self.assertEqual(empty["accounts"], 1)
        self.assertEqual(empty["reciprocal_rank"], 0)
        self.assertIsNone(empty["lift"])
        # Reciprocal rank searches the whole list even if the first hit is beyond k.
        self.assertEqual(outreach_by_date(rows, scores, k=1)[0]["reciprocal_rank"], 0.5)

    def test_future_activity_cannot_change_features(self):
        with tempfile.TemporaryDirectory() as folder:
            accounts, daily, endings = simulate(Path(folder), 8, 5)
        cutoff = 120
        endings[:3] = [cutoff, cutoff + 1, DAYS]
        for matrix in daily.values():
            matrix.fill(0)
        daily["sessions"][cutoff - 7, 1] = 3
        first = snapshot(accounts, daily, endings, cutoff, labeled=True)
        self.assertNotIn(accounts.account_id.iloc[0], first.account_id.to_numpy())
        self.assertEqual(int(first.iloc[0].churn_30d), 1)
        self.assertEqual(int(first.iloc[0].days_since_use_capped_90), 7)
        self.assertEqual(int(first.iloc[0].sessions_weekly_change), -3)
        self.assertEqual(int(first.iloc[1].days_since_use_capped_90), 90)
        for matrix in daily.values():
            matrix[cutoff + 1:] = 999
        pd.testing.assert_frame_equal(first, snapshot(accounts, daily, endings, cutoff, labeled=True))
        with self.assertRaises(ValueError):
            snapshot(accounts, daily, endings, DAYS - 1, labeled=True)

    def test_saved_scores_and_both_tree_traces(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            accounts, daily, endings = simulate(run / "data", 1000, 42)
            splits = make_splits(accounts, daily, endings)
            splits["current"].to_csv(run / "data" / "current_features.csv", index=False)
            summary = train(run, splits, 42, 1, len(accounts))
            self.assertTrue(set(summary["features"]).isdisjoint(METADATA))
            scores = score(run)
            self.assertEqual(len(scores), int((endings == DAYS).sum()))
            expected = max(summary["models"], key=lambda k: summary["models"][k]["validation"]["average_precision"])
            self.assertEqual(summary["winner"], expected)
            np.testing.assert_allclose(scores.churn_risk_30d, scores[f"{expected}_risk"])
            self.assertTrue(scores.churn_risk_30d.is_monotonic_decreasing)
            observed = scores.iloc[0]
            row = splits["current"].loc[splits["current"].account_id == observed.account_id]
            traces = trace_models(joblib.load(run / "models" / "fitted.joblib"), row)
            for key, trace in traces.items():
                for path, layout in zip(trace["paths"], trace["layouts"]):
                    node = 1
                    for _, _, operator, _ in path[:DRAWN_DEPTH]:
                        node = 2 * node + (operator in (">", ">="))
                    self.assertIn(node, layout)
                self.assertAlmostEqual(trace["calibrated_risk"], observed[f"{key}_risk"], places=6)
                self.assertAlmostEqual(trace["prefix_risks"][-1], trace["raw_risk"], places=6)


if __name__ == "__main__":
    unittest.main()
