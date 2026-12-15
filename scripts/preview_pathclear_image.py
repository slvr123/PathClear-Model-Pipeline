"""Run one image through an eleven-output PathClear checkpoint without training."""
import argparse
import json
from pathlib import Path
import time

import keras
import numpy as np
from PIL import Image
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import pathclear_stages  # noqa: F401 - register custom layers for model loading.
from pathclear_taxonomy import CLASS_NAMES, COLORS, NUM_CLASSES, colorize
from pathclear_pipeline import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--disable-class-ids",
        default="7,9",
        help="Comma-separated output IDs to suppress because they lack training labels.",
    )
    args = parser.parse_args()
    image_path = args.image.resolve()
    checkpoint = args.checkpoint.resolve()
    output = args.output_dir.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output}")
    try:
        disabled = tuple(sorted({int(item) for item in args.disable_class_ids.split(",") if item}))
    except ValueError as error:
        raise ValueError("--disable-class-ids must contain comma-separated integer IDs.") from error
    if any(class_id < 0 or class_id >= NUM_CLASSES for class_id in disabled):
        raise ValueError(f"Disabled IDs must be between 0 and {NUM_CLASSES - 1}.")

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    checkpoint_hash = sha256(checkpoint)
    model = keras.models.load_model(checkpoint, compile=False)
    if model.input_shape != (None, 512, 1024, 3) or model.output_shape != (
        None, 512, 1024, NUM_CLASSES
    ):
        raise ValueError(f"Expected 11-output 512x1024 model, got {model.input_shape}, {model.output_shape}.")
    weights_before = [weight.copy() for weight in model.get_weights()]

    with Image.open(image_path) as source:
        original = np.asarray(source.convert("RGB"))
    resized = tf.image.resize(original, [512, 1024], method="bilinear") / 255.0
    started = time.perf_counter()
    logits = model(resized[None, ...], training=False).numpy()[0]
    inference_seconds = time.perf_counter() - started
    if disabled:
        logits[..., list(disabled)] = -1e9
    ids = np.argmax(logits, axis=-1).astype(np.uint8)
    if np.any(np.isin(ids, disabled)):
        raise AssertionError("A disabled class appeared in the prediction.")
    restored = np.asarray(
        Image.fromarray(ids).resize((original.shape[1], original.shape[0]), Image.Resampling.NEAREST)
    )
    colored = colorize(restored)
    overlay = (0.55 * original + 0.45 * colored).astype(np.uint8)
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ids).save(output / "prediction_ids_512x1024.png")
    Image.fromarray(colored).save(output / "prediction_color.png")
    Image.fromarray(overlay).save(output / "prediction_overlay.png")

    active_ids = [class_id for class_id in range(NUM_CLASSES) if class_id not in disabled]
    counts = np.bincount(ids.ravel(), minlength=NUM_CLASSES)
    report = {
        "image": str(image_path),
        "original_size": [int(original.shape[1]), int(original.shape[0])],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "output_channels": NUM_CLASSES,
        "disabled_class_ids": list(disabled),
        "predicted_area_percent": {
            CLASS_NAMES[class_id]: float(counts[class_id] / ids.size * 100)
            for class_id in active_ids
        },
        "inference_seconds": inference_seconds,
        "weights_unchanged": all(
            np.array_equal(before, after)
            for before, after in zip(weights_before, model.get_weights())
        ),
        "accuracy": None,
        "note": "Unlabeled single-image visualization only; area percentages are not accuracy or confidence.",
    }
    if not report["weights_unchanged"] or sha256(checkpoint) != checkpoint_hash:
        raise AssertionError("Inference changed model weights or checkpoint bytes.")
    (output / "inference_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for axis, panel, title in zip(
        axes,
        (original, colored, overlay),
        ("Original", "Predicted classes", "Overlay"),
    ):
        axis.imshow(panel)
        axis.set_title(title)
        axis.axis("off")
    handles = [
        Patch(color=COLORS[class_id] / 255, label=CLASS_NAMES[class_id])
        for class_id in active_ids
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output / "comparison.png", dpi=140)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
