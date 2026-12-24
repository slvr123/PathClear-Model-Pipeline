"""Regression checks for the offline Manila record. No local dataset required."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from experiments.manila_v4 import archive


class ManilaArchiveTests(unittest.TestCase):
    def test_controls_and_experiments(self):
        with (archive.HERE / "comparison.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 16)
        for split, count in [("val", "37"), ("test", "39")]:
            scores = {
                r["model"]: float(r["miou7_pct"])
                for r in rows
                if r["split"] == split and r["frames"] == count
            }
            self.assertEqual(
                set(scores),
                {"original", "adapted", "adapted_manila", "V1", "V2", "V3", "V4", "V5"},
            )
        self.assertAlmostEqual(scores["V1"] - scores["original"], 23.83, places=2)
        self.assertAlmostEqual(scores["V2"] - scores["adapted_manila"], 16.92, places=2)

    def test_background_is_separate(self):
        labels = json.loads((archive.HERE / "classes.json").read_text())
        self.assertEqual(labels["labels"]["10"], "Background")
        self.assertEqual(labels["ignore_label"], 255)

    def test_unrecognized_input_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "snapshot"
            with self.assertRaises(ValueError):
                archive.restore(archive.HERE / "comparison.csv", target)
            self.assertFalse(target.exists())
