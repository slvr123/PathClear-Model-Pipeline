"""Rasterize CVAT for Images 1.1 polygon annotations into PathClear ID masks.

The CVAT XML and source images are read-only inputs. Unannotated pixels start
as Ignore (255); polygon labels use the PathClear taxonomy, including
Background (10). Unsupported shape types fail rather than being dropped.
"""
import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw

from pathclear_taxonomy import CLASS_IDS, CLASS_NAMES, IGNORE_LABEL


def _normalized(name):
    return " ".join(name.strip().lower().replace("_", " ").split())


_NAME_IDS = {_normalized(name): index for name, index in CLASS_IDS.items()}
_NAME_IDS.update({"ignore": IGNORE_LABEL, "void": IGNORE_LABEL})


def _image_path(images_dir, xml_name, basename_index):
    normalized_name = xml_name.replace("\\", "/").lstrip("./")
    candidate = images_dir.joinpath(*PurePosixPath(normalized_name).parts)
    if candidate.is_file():
        return candidate
    matches = basename_index.get(PurePosixPath(normalized_name).name, [])
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Image name is ambiguous in --images-dir: {xml_name}")
    raise FileNotFoundError(f"XML image is missing from --images-dir: {xml_name}")


def _parse_points(value, image_name):
    points = []
    try:
        for pair in value.split(";"):
            x_text, y_text = pair.split(",", maxsplit=1)
            point = (float(x_text), float(y_text))
            if not all(math.isfinite(coordinate) for coordinate in point):
                raise ValueError
            points.append(point)
    except ValueError as error:
        raise ValueError(f"Invalid polygon points in {image_name}: {value!r}") from error
    if len(points) < 3:
        raise ValueError(f"Polygon in {image_name} must contain at least three points.")
    return points


def _rasterize_image(image_element, images_dir, basename_index):
    name = image_element.get("name")
    if not name:
        raise ValueError("CVAT image entry has no name.")
    try:
        width, height = int(image_element.attrib["width"]), int(image_element.attrib["height"])
    except (KeyError, ValueError) as error:
        raise ValueError(f"CVAT image entry has invalid dimensions: {name}") from error
    if width <= 0 or height <= 0:
        raise ValueError(f"CVAT image entry has non-positive dimensions: {name}")

    source = _image_path(images_dir, name, basename_index)
    with Image.open(source) as image:
        if image.size != (width, height):
            raise ValueError(
                f"Image dimensions differ for {name}: XML {(width, height)}, "
                f"source {image.size}."
            )

    mask_image = Image.new("L", (width, height), color=IGNORE_LABEL)
    draw = ImageDraw.Draw(mask_image)
    polygons = []
    for order, shape in enumerate(image_element):
        if shape.tag != "polygon":
            raise ValueError(
                f"Unsupported CVAT shape <{shape.tag}> in {name}; "
                "this converter only rasterizes polygons."
            )
        label = shape.get("label")
        if not label:
            raise ValueError(f"Polygon in {name} has no label.")
        normalized_label = _normalized(label)
        if normalized_label not in _NAME_IDS:
            raise ValueError(
                f"Unknown CVAT label {label!r} in {name}; expected one of "
                f"{', '.join(CLASS_NAMES)} or Ignore."
            )
        if shape.get("outside", "0") == "1":
            raise ValueError(f"Outside polygons are not supported in {name}.")
        points = _parse_points(shape.get("points", ""), name)
        try:
            z_order = int(shape.get("z_order", "0"))
        except ValueError as error:
            raise ValueError(f"Invalid polygon z_order in {name}.") from error
        polygons.append((z_order, order, points, _NAME_IDS[normalized_label]))

    for _, _, points, class_id in sorted(polygons, key=lambda item: (item[0], item[1])):
        draw.polygon(points, fill=class_id)
    return np.asarray(mask_image, dtype=np.uint8), source


def convert_cvat_xml(xml_path, images_dir, output_dir):
    """Convert CVAT polygon XML to original-resolution, single-channel PNG masks."""
    xml_path, images_dir, output_dir = map(Path, (xml_path, images_dir, output_dir))
    if not xml_path.is_file():
        raise FileNotFoundError(f"CVAT XML not found: {xml_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {output_dir}")

    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as error:
        raise ValueError(f"Invalid CVAT XML: {error}") from error
    if root.tag != "annotations":
        raise ValueError(f"Expected CVAT <annotations> XML, found <{root.tag}>.")
    version = root.findtext("version")
    if version and version.strip() != "1.1":
        raise ValueError(f"Expected CVAT annotations version 1.1, found {version!r}.")

    image_files = [path for path in images_dir.rglob("*") if path.is_file()]
    basename_index = {}
    for path in image_files:
        basename_index.setdefault(path.name, []).append(path)

    image_elements = root.findall("image")
    if not image_elements:
        raise ValueError("CVAT XML contains no <image> entries.")

    converted, seen_outputs = [], set()
    for image_element in image_elements:
        image_name = image_element.get("name", "")
        output_name = Path(image_name.replace("\\", "/")).stem + ".png"
        if not output_name or output_name == ".png" or output_name in seen_outputs:
            raise ValueError(f"Image names produce a duplicate or invalid mask name: {image_name}")
        seen_outputs.add(output_name)
        mask, source = _rasterize_image(image_element, images_dir, basename_index)
        converted.append((output_name, mask, source, image_name))

    output_dir.mkdir(parents=True, exist_ok=True)
    files, totals = [], np.zeros(256, dtype=np.int64)
    for output_name, mask, source, image_name in converted:
        output_path = output_dir / output_name
        Image.fromarray(mask).save(output_path)
        counts = np.bincount(mask.ravel(), minlength=256)
        totals += counts
        files.append({
            "image": image_name,
            "source_image": str(source),
            "mask": str(output_path),
            "size": [int(mask.shape[1]), int(mask.shape[0])],
            "class_pixels": {CLASS_NAMES[i]: int(counts[i]) for i in range(len(CLASS_NAMES))},
            "ignored_pixels": int(counts[IGNORE_LABEL]),
        })

    total_pixels = int(totals.sum())
    report = {
        "xml": str(xml_path),
        "images_dir": str(images_dir),
        "masks": len(files),
        "class_pixels": {CLASS_NAMES[i]: int(totals[i]) for i in range(len(CLASS_NAMES))},
        "ignored_pixels": int(totals[IGNORE_LABEL]),
        "ignored_fraction": float(totals[IGNORE_LABEL] / total_pixels) if total_pixels else 1.0,
        "files": files,
        "split_assignment": "not set; decide splits separately before training",
    }
    (output_dir / "conversion_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True, help="CVAT for Images 1.1 annotations.xml.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory containing exported source images.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New, empty directory for ID masks and report.")
    args = parser.parse_args()
    report = convert_cvat_xml(args.xml, args.images_dir, args.output_dir)
    print(f"Converted {report['masks']} polygon-annotated images.")
    print(f"Output masks: {args.output_dir}")
    print(f"Ignored pixels: {100 * report['ignored_fraction']:.1f}%")
    print("No train/validation/test split was assigned.")


if __name__ == "__main__":
    main()
