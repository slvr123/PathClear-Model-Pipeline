"""Compare saved PathClear ID predictions with one reviewed ID mask."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pathclear_taxonomy import (
    CLASS_NAMES,
    COLORS,
    IGNORE_COLOR,
    IGNORE_LABEL,
    NUM_CLASSES,
    colorize,
)


def evaluate_mask(truth, prediction):
    truth = np.asarray(truth)
    prediction = np.asarray(prediction)
    if truth.ndim != 2 or prediction.ndim != 2:
        raise ValueError("Ground truth and predictions must be single-channel ID masks.")
    if truth.shape != prediction.shape:
        raise ValueError(
            f"Ground truth and prediction dimensions differ: {truth.shape} vs {prediction.shape}."
        )
    valid_truth = (truth == IGNORE_LABEL) | ((truth >= 0) & (truth < NUM_CLASSES))
    if not np.all(valid_truth):
        raise ValueError("Ground truth contains IDs outside 0..10 and Ignore=255.")
    if np.any((prediction < 0) | (prediction >= NUM_CLASSES)):
        raise ValueError("Prediction contains IDs outside 0..10.")

    valid = truth != IGNORE_LABEL
    y_true = truth[valid].astype(np.int64)
    y_pred = prediction[valid].astype(np.int64)
    confusion = np.bincount(
        y_true * NUM_CLASSES + y_pred,
        minlength=NUM_CLASSES * NUM_CLASSES,
    ).reshape(NUM_CLASSES, NUM_CLASSES)
    per_class = {}
    supported_ious = []
    present_union_ious = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        true_positive = int(confusion[class_id, class_id])
        target_pixels = int(confusion[class_id, :].sum())
        predicted_pixels = int(confusion[:, class_id].sum())
        union = target_pixels + predicted_pixels - true_positive
        iou = true_positive / union if union else None
        precision = true_positive / predicted_pixels if predicted_pixels else None
        recall = true_positive / target_pixels if target_pixels else None
        per_class[class_name] = {
            "target_pixels": target_pixels,
            "predicted_pixels": predicted_pixels,
            "intersection_over_union": iou,
            "precision": precision,
            "recall": recall,
        }
        if target_pixels > 0 and iou is not None:
            supported_ious.append(iou)
        if union > 0:
            present_union_ious.append(iou)

    valid_pixels = int(valid.sum())
    return {
        "valid_pixels": valid_pixels,
        "ignored_pixels": int((~valid).sum()),
        "pixel_accuracy": (
            float(np.trace(confusion) / valid_pixels) if valid_pixels else None
        ),
        "mean_iou_ground_truth_supported_classes": (
            float(np.mean(supported_ious)) if supported_ious else None
        ),
        "mean_iou_all_classes_with_nonzero_union": (
            float(np.mean(present_union_ious)) if present_union_ious else None
        ),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def _read_mask(path, target_size=None):
    with Image.open(path) as image:
        if image.mode not in ("L", "P", "I", "I;16"):
            raise ValueError(f"Expected a single-channel ID mask: {path} (mode {image.mode})")
        if target_size is not None and image.size != target_size:
            image = image.resize(target_size, Image.Resampling.NEAREST)
        return np.asarray(image).astype(np.int32)


def _parse_prediction(value):
    if "=" not in value:
        raise ValueError("Predictions must use LABEL=PATH syntax.")
    label, path = value.split("=", 1)
    if not label.strip() or not path.strip():
        raise ValueError("Prediction labels and paths must both be nonempty.")
    return label.strip(), Path(path).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--prediction", action="append", required=True,
                        help="Saved prediction in LABEL=PATH format; repeat for each model.")
    parser.add_argument(
        "--disabled-class-ids",
        default="",
        help="Comma-separated prediction IDs suppressed before argmax.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    image_path, mask_path = args.image.resolve(), args.mask.resolve()
    output = args.output_dir.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not mask_path.is_file():
        raise FileNotFoundError(f"Mask not found: {mask_path}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output}")

    with Image.open(image_path) as source:
        original = np.asarray(source.convert("RGB"))
    truth = _read_mask(mask_path, (original.shape[1], original.shape[0]))
    predictions = [_parse_prediction(item) for item in args.prediction]
    if len({label for label, _ in predictions}) != len(predictions):
        raise ValueError("Prediction labels must be unique.")
    try:
        disabled = sorted({
            int(item) for item in args.disabled_class_ids.split(",") if item.strip()
        })
    except ValueError as error:
        raise ValueError("--disabled-class-ids must contain integer IDs.") from error
    if any(class_id < 0 or class_id >= NUM_CLASSES for class_id in disabled):
        raise ValueError(f"Disabled IDs must be between 0 and {NUM_CLASSES - 1}.")

    header_height = 36
    panel_width, panel_height = original.shape[1], original.shape[0]
    sheet = Image.new(
        "RGB",
        (panel_width * (2 + len(predictions)), panel_height + header_height),
        (248, 248, 248),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    def paste_panel(index, label, panel):
        left = index * panel_width
        draw.text((left + 8, 10), label, fill=(0, 0, 0), font=font)
        sheet.paste(Image.fromarray(panel).convert("RGB"), (left, header_height))

    paste_panel(0, "Original", original)
    paste_panel(1, "Ground truth", colorize(truth))
    reports = {}
    for index, (label, prediction_path) in enumerate(predictions, start=2):
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Prediction not found: {prediction_path}")
        prediction = _read_mask(prediction_path, (panel_width, panel_height))
        reports[label] = {
            "prediction": str(prediction_path),
            **evaluate_mask(truth, prediction),
        }
        paste_panel(index, label, colorize(prediction))

    output.mkdir(parents=True, exist_ok=True)
    sheet.save(output / "evaluation_comparison.png")
    report = {
        "image": str(image_path),
        "ground_truth_mask": str(mask_path),
        "image_size": [panel_width, panel_height],
        "disabled_prediction_class_ids": disabled,
        "evaluation_scope": (
            "Single annotated image. Diagnostic only; not a statistically reliable "
            "estimate of generalization."
        ),
        "classes": list(CLASS_NAMES),
        "class_colors_rgb": COLORS.tolist(),
        "ignore_label": IGNORE_LABEL,
        "ignore_color_rgb": IGNORE_COLOR.tolist(),
        "models": reports,
    }
    (output / "evaluation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
