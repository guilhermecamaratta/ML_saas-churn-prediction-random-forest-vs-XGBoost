"""Small, deterministic checks for the boundaries that could change a forecast."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from features import METADATA, churn_labels, snapshot
from settings import CUTOFFS, DAYS, HORIZON
from simulate import simulate
from train import train
from features import make_splits
from score_accounts import score
from tree_traces import trace_models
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
                self.assertAlmostEqual(trace["calibrated_risk"], observed[f"{key}_risk"], places=6)
                self.assertAlmostEqual(trace["prefix_risks"][-1], trace["raw_risk"], places=6)


if __name__ == "__main__":
    unittest.main()
