"""Unit tests for leakage guards, match-grouped splits, and probability metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from load_data import (  # noqa: E402
    evaluate_probabilistic_predictions,
    expected_calibration_error,
    get_match_grouped_split,
    load_clean_shots,
)


class TestXGPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shots = load_clean_shots(exclude_corners=True)

    def test_load_clean_shots_no_leakage_or_invalid_events(self) -> None:
        forbidden = [
            c for c in self.shots.columns if "statsbomb" in c.lower() or c.lower() == "xg"
        ]
        self.assertEqual(forbidden, [], f"Leakage columns detected: {forbidden}")
        self.assertGreater(len(self.shots), 20_000)

        if "shot_type" in self.shots.columns:
            self.assertNotIn("Penalty", self.shots["shot_type"].values)
            self.assertNotIn("Corner", self.shots["shot_type"].values)

        if "x" in self.shots.columns:
            self.assertGreaterEqual(float(self.shots["x"].min()), 60.0)

    def test_match_grouped_split_zero_overlap(self) -> None:
        train_idx, test_idx = get_match_grouped_split(self.shots)
        train_matches = set(self.shots.iloc[train_idx]["match_id"].unique())
        test_matches = set(self.shots.iloc[test_idx]["match_id"].unique())
        self.assertEqual(len(train_matches.intersection(test_matches)), 0)
        self.assertGreater(len(train_idx), len(test_idx))

    def test_expected_calibration_error_bounds(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_perfect = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(expected_calibration_error(y_true, y_perfect), 0.0, places=9)

        y_mid = np.array([0.2, 0.3, 0.7, 0.8])
        ece = expected_calibration_error(y_true, y_mid, n_bins=10)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

    def test_evaluate_probabilistic_predictions_keys_and_ranges(self) -> None:
        y_true = np.array([0, 0, 0, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.15, 0.8, 0.25, 0.7, 0.3, 0.9])
        metrics = evaluate_probabilistic_predictions(y_true, y_prob)

        expected_keys = {
            "roc_auc",
            "pr_auc",
            "log_loss",
            "brier_score",
            "ece_10bins",
            "pred_mean",
            "actual_mean",
        }
        self.assertEqual(set(metrics.keys()), expected_keys)
        self.assertGreaterEqual(metrics["roc_auc"], 0.0)
        self.assertLessEqual(metrics["roc_auc"], 1.0)
        self.assertGreaterEqual(metrics["brier_score"], 0.0)
        self.assertLessEqual(metrics["brier_score"], 1.0)
        self.assertAlmostEqual(metrics["actual_mean"], 3 / 8, places=9)


if __name__ == "__main__":
    unittest.main()
