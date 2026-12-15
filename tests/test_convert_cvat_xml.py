"""Tests for converting CVAT for Images 1.1 polygon XML to PathClear masks."""
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from pathclear_taxonomy import CLASS_IDS, IGNORE_LABEL
from scripts.convert_cvat_xml import convert_cvat_xml


def _temp_dir():
    return Path(tempfile.mkdtemp())


def _write_xml(path, shapes, width=8, height=6):
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    image = ET.SubElement(
        root, "image", id="0", name="frame.jpg", width=str(width), height=str(height)
    )
    for label, points, z_order in shapes:
        ET.SubElement(
            image,
            "polygon",
            label=label,
            points=points,
            z_order=str(z_order),
            occluded="0",
        )
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


class CvatXmlConversionTests(unittest.TestCase):
    def setUp(self):
        self.root = _temp_dir()
        self.images = self.root / "images"
        self.images.mkdir()
        Image.new("RGB", (8, 6), color=(100, 100, 100)).save(self.images / "frame.jpg")
        self.xml = self.root / "annotations.xml"

    def test_rasterizes_pathclear_ids_and_leaves_unlabeled_pixels_ignored(self):
        _write_xml(
            self.xml,
            [
                ("Road", "0,0;3,0;3,5;0,5", 0),
                ("Background", "5,0;7,0;7,5;5,5", 0),
            ],
        )
        output = self.root / "masks"
        report = convert_cvat_xml(self.xml, self.images, output)

        with Image.open(output / "frame.png") as saved:
            self.assertEqual(saved.mode, "L")
            self.assertEqual(saved.size, (8, 6))
            mask = np.array(saved)
        self.assertEqual(mask[2, 2], CLASS_IDS["Road"])
        self.assertEqual(mask[2, 6], CLASS_IDS["Background"])
        self.assertEqual(mask[2, 4], IGNORE_LABEL)
        self.assertEqual(report["masks"], 1)
        self.assertEqual(report["split_assignment"], "not set; decide splits separately before training")

    def test_higher_z_order_polygon_overwrites_lower_polygon(self):
        _write_xml(
            self.xml,
            [
                ("Road", "0,0;7,0;7,5;0,5", 0),
                ("Obstacle", "2,1;5,1;5,4;2,4", 1),
            ],
        )
        convert_cvat_xml(self.xml, self.images, self.root / "masks")
        mask = np.array(Image.open(self.root / "masks" / "frame.png"))
        self.assertEqual(mask[2, 3], CLASS_IDS["Obstacle"])
        self.assertEqual(mask[2, 1], CLASS_IDS["Road"])

    def test_rejects_non_polygon_shape_instead_of_dropping_it(self):
        root = ET.Element("annotations")
        ET.SubElement(root, "version").text = "1.1"
        image = ET.SubElement(root, "image", name="frame.jpg", width="8", height="6")
        ET.SubElement(image, "box", label="Obstacle", xtl="1", ytl="1", xbr="4", ybr="4")
        ET.ElementTree(root).write(self.xml, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "only rasterizes polygons"):
            convert_cvat_xml(self.xml, self.images, self.root / "masks")

    def test_rejects_unknown_label(self):
        _write_xml(self.xml, [("Pothole", "0,0;4,0;4,5", 0)])
        with self.assertRaisesRegex(ValueError, "Unknown CVAT label"):
            convert_cvat_xml(self.xml, self.images, self.root / "masks")

    def test_rejects_image_dimension_mismatch(self):
        _write_xml(self.xml, [("Road", "0,0;4,0;4,5", 0)], width=9)
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            convert_cvat_xml(self.xml, self.images, self.root / "masks")

    def test_refuses_nonempty_output(self):
        _write_xml(self.xml, [("Road", "0,0;4,0;4,5", 0)])
        output = self.root / "masks"
        output.mkdir()
        (output / "keep.txt").write_text("untouched")
        with self.assertRaises(FileExistsError):
            convert_cvat_xml(self.xml, self.images, output)
        self.assertEqual((output / "keep.txt").read_text(), "untouched")


if __name__ == "__main__":
    unittest.main()
