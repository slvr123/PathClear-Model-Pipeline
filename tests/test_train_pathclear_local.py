"""Tests for local training pair safety and mask validation."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.train_pathclear_local import collect_local_pairs


class LocalTrainingPairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root / "images"
        self.masks = self.root / "masks"
        self.images.mkdir()
        self.masks.mkdir()
        self.heldout = self.root / "heldout.jpg"
        Image.new("RGB", (8, 4)).save(self.heldout)

    def tearDown(self):
        self.temp.cleanup()

    def test_selects_annotated_images_and_skips_unannotated_frames(self):
        Image.new("RGB", (8, 4)).save(self.images / "frame.jpg")
        Image.new("RGB", (8, 4)).save(self.images / "without_mask.jpg")
        Image.fromarray(np.zeros((4, 8), dtype=np.uint8)).save(self.masks / "frame.png")

        pairs = collect_local_pairs(self.images, self.masks, self.heldout, 1)

        self.assertEqual(len(pairs), 1)
        self.assertEqual(Path(pairs[0][0]).name, "frame.jpg")

    def test_refuses_to_include_the_heldout_raw_image(self):
        heldout_in_training_dir = self.images / self.heldout.name
        Image.new("RGB", (8, 4)).save(heldout_in_training_dir)
        Image.fromarray(np.zeros((4, 8), dtype=np.uint8)).save(
            self.masks / f"{self.heldout.stem}.png"
        )

        with self.assertRaisesRegex(ValueError, "Held-out raw image"):
            collect_local_pairs(self.images, self.masks, heldout_in_training_dir, 1)

    def test_rejects_non_pathclear_mask_ids(self):
        Image.new("RGB", (8, 4)).save(self.images / "frame.jpg")
        invalid = np.full((4, 8), 11, dtype=np.uint8)
        Image.fromarray(invalid).save(self.masks / "frame.png")

        with self.assertRaisesRegex(ValueError, "Invalid class IDs"):
            collect_local_pairs(self.images, self.masks, self.heldout, 1)

    def test_rejects_dimension_mismatch(self):
        Image.new("RGB", (8, 4)).save(self.images / "frame.jpg")
        Image.fromarray(np.zeros((3, 8), dtype=np.uint8)).save(
            self.masks / "frame.png"
        )

        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            collect_local_pairs(self.images, self.masks, self.heldout, 1)


if __name__ == "__main__":
    unittest.main()
