"""Verify the KPV checkpoint score uses only Cityscapes-supervised classes."""
import unittest

import keras
import tensorflow as tf

from pathclear_pipeline import compile_pathclear
from pathclear_taxonomy import NUM_CLASSES
from scripts.train_pathclear_kpv import (
    CityscapesSupportedMetrics,
    HarmonicFloodScore,
)


class KpvCheckpointMetricTests(unittest.TestCase):
    def test_supported_cityscapes_iou_includes_background_not_untrained_slots(self):
        inputs = keras.Input((1, 1, 1))
        logits = keras.layers.Conv2D(
            NUM_CLASSES,
            1,
            kernel_initializer="zeros",
            bias_initializer=keras.initializers.Constant(
                [0.0] * (NUM_CLASSES - 1) + [1.0]
            ),
        )(inputs)
        model = keras.Model(inputs, logits)
        compile_pathclear(model)
        images = tf.zeros((2, 1, 1, 1))
        targets = tf.constant([[[0]], [[10]]], dtype=tf.int32)
        weights = tf.ones((2, 1, 1))
        model.test_on_batch(images, targets, sample_weight=weights)

        logs = {}
        city_metrics = CityscapesSupportedMetrics()
        city_metrics.set_model(model)
        city_metrics.on_epoch_end(0, logs)

        # Background is predicted for both pixels: Road IoU=0, Background IoU=1/2.
        self.assertAlmostEqual(logs[CityscapesSupportedMetrics.NAME], 0.25)
        score = HarmonicFloodScore()
        score_logs = {
            **logs,
            "val_mean_iou": 0.99,
            "val_kpv_iou": 0.5,
            "val_kpv_pred_fraction": 0.1,
            "val_kpv_true_fraction": 0.1,
        }
        score.on_epoch_end(0, score_logs)
        self.assertAlmostEqual(score_logs[HarmonicFloodScore.NAME], 1 / 3)


if __name__ == "__main__":
    unittest.main()
