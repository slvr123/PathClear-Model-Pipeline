"""Tests for deterministic KPV source-video split selection."""
import tempfile
import unittest
from pathlib import Path

from scripts.create_kpv_split_manifest import (
    _allocate_weather_targets,
    _choose_groups,
    build_split_manifest,
)


class KpvSplitSelectionTests(unittest.TestCase):
    def test_weather_targets_preserve_total_and_proportions(self):
        counts = {"cloudy": 60, "night": 60, "rainy": 60, "sunny": 120}
        targets = _allocate_weather_targets(counts, 58)
        self.assertEqual(targets, {"cloudy": 12, "night": 12, "rainy": 11, "sunny": 23})
        self.assertEqual(sum(targets.values()), 58)

    def test_group_selection_is_exact_deterministic_and_never_splits_group(self):
        groups = {
            "video-a": ["a0", "a1"],
            "video-b": ["b0"],
            "video-c": ["c0", "c1", "c2"],
            "video-d": ["d0", "d1"],
        }
        first = _choose_groups(groups, 4, seed=7)
        second = _choose_groups(groups, 4, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(sum(len(groups[group]) for group in first), 4)
        three = _choose_groups(groups, 3, seed=7)
        self.assertEqual(sum(len(groups[group]) for group in three), 3)

    def test_rejects_unattainable_group_target(self):
        with self.assertRaisesRegex(ValueError, "Cannot select exactly"):
            _choose_groups({"a": ["a1", "a2"], "b": ["b1", "b2"]}, 3, seed=1)

    def test_manifest_pairs_real_masks_and_keeps_synthetic_train_only(self):
        root = Path(tempfile.mkdtemp())
        for source, weather, names in (
            ("Real-world dataset", "sunny", ("20260101_120000.mp4_0001 (Custom).jpg",
                                               "20260101_120000.mp4_0002 (Custom).jpg",
                                               "20260101_120010.mp4_0001 (Custom).jpg")),
            ("Synthetic dataset", "sunny", ("synthetic_1.jpg",)),
        ):
            image_dir = root / source / weather / "images"
            mask_dir = root / source / weather / "masks"
            image_dir.mkdir(parents=True)
            mask_dir.mkdir(parents=True)
            for name in names:
                (image_dir / name).write_bytes(b"image")
                stem = Path(name).stem
                (mask_dir / f"{stem}_mask{Path(name).suffix}").write_bytes(b"mask")

        manifest = build_split_manifest(root, validation_real=1, seed=42)
        real_items = [item for item in manifest["items"] if item["source"] == "real"]
        synthetic_items = [item for item in manifest["items"] if item["source"] == "synthetic"]
        self.assertEqual(manifest["real_train"], 2)
        self.assertEqual(manifest["real_validation_actual"], 1)
        self.assertEqual(len(synthetic_items), 1)
        self.assertEqual({item["split"] for item in synthetic_items}, {"train"})
        groups_by_split = {}
        for item in real_items:
            previous = groups_by_split.setdefault(item["source_group"], item["split"])
            self.assertEqual(previous, item["split"])


if __name__ == "__main__":
    unittest.main()
