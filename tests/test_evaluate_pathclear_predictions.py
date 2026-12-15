"""Tests for PathClear mask evaluation metrics."""
import unittest

import numpy as np

from pathclear_taxonomy import IGNORE_LABEL
from scripts.evaluate_pathclear_predictions import evaluate_mask


class EvaluatePathClearPredictionsTests(unittest.TestCase):
    def test_computes_per_class_metrics_and_excludes_ignored_truth(self):
        truth = np.array([[0, 0, 1, 1, IGNORE_LABEL]], dtype=np.uint8)
        prediction = np.array([[0, 1, 1, 2, 2]], dtype=np.uint8)

        report = evaluate_mask(truth, prediction)

        self.assertEqual(report["valid_pixels"], 4)
        self.assertEqual(report["ignored_pixels"], 1)
        self.assertAlmostEqual(report["pixel_accuracy"], 0.5)
        self.assertAlmostEqual(
            report["per_class"]["Road"]["intersection_over_union"], 0.5
        )
        self.assertAlmostEqual(
            report["per_class"]["Sidewalk"]["intersection_over_union"], 1 / 3
        )
        self.assertIsNone(report["per_class"]["Person"]["recall"])
        self.assertAlmostEqual(
            report["per_class"]["Person"]["precision"], 0.0
        )

    def test_rejects_mismatched_mask_shapes(self):
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            evaluate_mask(np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 3), dtype=np.uint8))

    def test_rejects_invalid_class_ids(self):
        truth = np.array([[11]], dtype=np.uint8)
        prediction = np.array([[0]], dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "Ground truth contains IDs"):
            evaluate_mask(truth, prediction)


if __name__ == "__main__":
    unittest.main()
