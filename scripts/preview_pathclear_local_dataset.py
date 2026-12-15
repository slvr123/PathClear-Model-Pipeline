"""Create a contact sheet of local training photos, masks, and predictions."""
import argparse
import json
import time
from pathlib import Path

import keras
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tensorflow as tf

from pathclear_pipeline import sha256
from pathclear_taxonomy import CLASS_NAMES, COLORS, IGNORE_LABEL, NUM_CLASSES, colorize
from scripts.train_pathclear_local import (
    DEFAULT_HELDOUT,
    DEFAULT_IMAGES,
    DEFAULT_MASKS,
    collect_local_pairs,
)

IMAGE_HEIGHT, IMAGE_WIDTH = 512, 1024
DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[1]
    / "checkpoints/pathclear_11class/local_pilot_gpu_5ep_20261212/best.keras"
)


def _resize_panel(panel, size, resampling):
    return Image.fromarray(panel).resize(size, resampling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--masks-dir", type=Path, default=DEFAULT_MASKS)
    parser.add_argument("--heldout-image", type=Path, default=DEFAULT_HELDOUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=25)
    parser.add_argument("--disable-class-ids", default="9")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output}")
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    disabled = tuple(sorted({
        int(item) for item in args.disable_class_ids.split(",") if item
    }))
    if any(class_id < 0 or class_id >= NUM_CLASSES for class_id in disabled):
        raise ValueError(f"Disabled IDs must be between 0 and {NUM_CLASSES - 1}.")

    pairs = collect_local_pairs(
        args.images_dir, args.masks_dir, args.heldout_image, args.expected_count
    )
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    checkpoint_hash = sha256(checkpoint)
    model = keras.models.load_model(checkpoint, compile=False)
    expected_input = (None, IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    expected_output = (None, IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CLASSES)
    if model.input_shape != expected_input or model.output_shape != expected_output:
        raise ValueError(
            f"Expected an ungated 11-output model; got "
            f"{model.input_shape} -> {model.output_shape}."
        )
    weights_before = [weight.copy() for weight in model.get_weights()]

    panel_width, panel_height = 320, 160
    label_height, header_height = 24, 34
    sheet_width = panel_width * 3
    sheet_height = header_height + len(pairs) * (panel_height + label_height)
    sheet = Image.new("RGB", (sheet_width, sheet_height), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    headings = ("Photo", "CVAT mask", "Pilot prediction")
    for index, title in enumerate(headings):
        draw.text((index * panel_width + 8, 8), title, fill=(0, 0, 0), font=font)

    results = []
    started = time.perf_counter()
    for row, (image_path, mask_path) in enumerate(pairs):
        with Image.open(image_path) as source:
            original = np.asarray(source.convert("RGB"))
        with Image.open(mask_path) as source_mask:
            truth = np.asarray(source_mask)
        if truth.ndim != 2 or truth.shape != original.shape[:2]:
            raise ValueError(f"Expected matching single-channel mask for {image_path}.")
        valid = (truth < NUM_CLASSES)
        valid |= truth == IGNORE_LABEL
        if not np.all(valid):
            raise ValueError(f"Invalid PathClear ID in {mask_path}.")

        resized = tf.image.resize(original, [IMAGE_HEIGHT, IMAGE_WIDTH], method="bilinear") / 255.0
        logits = model(resized[None, ...], training=False).numpy()[0]
        if disabled:
            logits[..., list(disabled)] = -1e9
        prediction = np.argmax(logits, axis=-1).astype(np.uint8)
        prediction = np.asarray(
            Image.fromarray(prediction).resize(
                (original.shape[1], original.shape[0]), Image.Resampling.NEAREST
            )
        )
        if np.any(np.isin(prediction, disabled)):
            raise AssertionError(f"Disabled output class appeared for {image_path.name}.")

        row_top = header_height + row * (panel_height + label_height)
        draw.text((8, row_top + 3), Path(image_path).name, fill=(0, 0, 0), font=font)
        panels = (
            (original, Image.Resampling.BILINEAR),
            (colorize(truth), Image.Resampling.NEAREST),
            (colorize(prediction), Image.Resampling.NEAREST),
        )
        for column, (panel, resampling) in enumerate(panels):
            image = _resize_panel(panel, (panel_width, panel_height), resampling)
            sheet.paste(image, (column * panel_width, row_top + label_height))
        results.append({
            "image": image_path,
            "mask": mask_path,
            "size": [int(original.shape[1]), int(original.shape[0])],
            "ignored_pixel_fraction": float(np.mean(truth == IGNORE_LABEL)),
        })

    output.mkdir(parents=True, exist_ok=True)
    sheet.save(output / "contact_sheet.png")
    weights_unchanged = all(
        np.array_equal(before, after)
        for before, after in zip(weights_before, model.get_weights())
    )
    if not weights_unchanged or sha256(checkpoint) != checkpoint_hash:
        raise AssertionError("Preview changed model weights or checkpoint bytes.")
    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "weights_unchanged": weights_unchanged,
        "sample_count": len(results),
        "disabled_class_ids": list(disabled),
        "samples": results,
        "elapsed_seconds": time.perf_counter() - started,
        "evaluation_scope": (
            "Training-image visualization only. These images were used for fine-tuning; "
            "predictions are in-sample and are not an independent accuracy estimate."
        ),
        "class_names": list(CLASS_NAMES),
    }
    (output / "preview_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
