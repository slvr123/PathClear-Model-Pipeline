"""Fine-tune the PathClear classifier on reviewed local masks.

All local annotations are training-only. Cityscapes and held-out KPV metrics
select the checkpoint; the required held-out raw image is never loaded for
training. ``--local-only`` excludes Cityscapes and KPV from training batches
while retaining both validation streams. The source KPV checkpoint is left
unchanged.
"""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import keras
import numpy as np
from PIL import Image
import tensorflow as tf

from dataset_loader import collect_pairs
from kpv_loader import (
    attach_teacher_labels,
    make_kpv_dataset,
    pairs_from_split_manifest,
)
from pathclear_pipeline import compile_pathclear, sha256
from pathclear_taxonomy import CLASS_NAMES, IGNORE_LABEL, NUM_CLASSES
from scripts.train_pathclear_kpv import (
    Checks,
    CityscapesSupportedMetrics,
    HarmonicFloodScore,
    KpvFullFrameMetrics,
    Tee,
    cityscapes_dataset,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
IMAGE_HEIGHT, IMAGE_WIDTH = 512, 1024
DEFAULT_START = ROOT / "checkpoints/pathclear_11class/cityscapes_kpv_teacher_gpu_10ep_20261212/best.keras"
DEFAULT_IMAGES = Path("/mnt/c/datasets/local-annotated/marikina-annotated/marikina-up")
DEFAULT_MASKS = Path("/mnt/c/datasets/local-annotated/marikina-annotated/pathclear_masks")
DEFAULT_HELDOUT = Path("/mnt/c/datasets/local/Espana_Split/Validation/dataset_espanya_000044.jpg")
DEFAULT_TEACHER_MANIFEST = ROOT / "checkpoints/pathclear_11class/kpv_teacher_labels_20261212/teacher_manifest.json"
DEFAULT_SPLIT_MANIFEST = Path("/home/nacsi/microseg_runs/crosswalk_split.json")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def collect_local_pairs(images_dir, masks_dir, heldout_image, expected_count):
    images_dir, masks_dir = images_dir.resolve(), masks_dir.resolve()
    heldout_image = heldout_image.resolve()
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Local image directory not found: {images_dir}")
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Local mask directory not found: {masks_dir}")
    if not heldout_image.is_file():
        raise FileNotFoundError(f"Held-out image not found: {heldout_image}")

    image_by_stem = {}
    for path in sorted(images_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            key = path.stem.casefold()
            if key in image_by_stem:
                raise ValueError(f"Ambiguous local image stem {path.stem!r}.")
            image_by_stem[key] = path.resolve()

    pairs = []
    masks = sorted(masks_dir.glob("*.png"))
    if not masks:
        raise ValueError(f"No PNG masks found in {masks_dir}.")
    seen_stems = set()
    for mask_path in masks:
        key = mask_path.stem.casefold()
        if key in seen_stems:
            raise ValueError(f"Duplicate local mask stem {mask_path.stem!r}.")
        seen_stems.add(key)
        image_path = image_by_stem.get(key)
        if image_path is None:
            raise FileNotFoundError(f"No matching image for local mask: {mask_path}")
        if image_path == heldout_image:
            raise ValueError("Held-out raw image cannot be included in local training.")
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                raise ValueError(
                    f"Image/mask dimensions differ for {mask_path.stem}: "
                    f"{image.size} versus {mask.size}."
                )
            labels = np.asarray(mask)
            if labels.ndim != 2:
                raise ValueError(f"Expected a single-channel ID mask: {mask_path}")
            present = np.unique(labels)
            invalid = present[(present != IGNORE_LABEL) & ((present < 0) | (present >= NUM_CLASSES))]
            if invalid.size:
                raise ValueError(
                    f"Invalid class IDs in {mask_path}: {invalid.tolist()}; "
                    f"expected 0..{NUM_CLASSES - 1} or {IGNORE_LABEL}."
                )
        pairs.append((str(image_path), str(mask_path.resolve())))

    if len(pairs) != expected_count:
        raise ValueError(f"Expected {expected_count} annotated image/mask pairs; found {len(pairs)}.")
    if not pairs:
        raise ValueError("Local training pairs must not be empty.")
    print(
        f"Local training pairs: {len(pairs)}; "
        f"unannotated images excluded: {len(image_by_stem) - len(pairs)}",
        flush=True,
    )
    return pairs


def load_local_pair(image_path, mask_path):
    image = tf.io.decode_image(
        tf.io.read_file(image_path), channels=3, expand_animations=False
    )
    image = tf.image.resize(image, [IMAGE_HEIGHT, IMAGE_WIDTH], method="bilinear")
    image = tf.cast(image, tf.float32) / 255.0
    mask = tf.io.decode_png(tf.io.read_file(mask_path), channels=1)
    mask = tf.image.resize(
        tf.cast(mask, tf.float32), [IMAGE_HEIGHT, IMAGE_WIDTH], method="nearest"
    )
    mask = tf.cast(tf.squeeze(mask, axis=-1), tf.int32)
    valid = (mask >= 0) & (mask < NUM_CLASSES)
    tf.debugging.assert_equal(
        tf.reduce_all(valid | (mask == IGNORE_LABEL)),
        True,
        message="Local masks must contain only PathClear IDs or Ignore=255.",
    )
    targets = tf.where(valid, mask, 0)
    weights = tf.cast(valid, tf.float32)
    return image, targets, weights


def local_dataset(pairs, seed):
    images, masks = zip(*pairs)
    data = tf.data.Dataset.from_tensor_slices((list(images), list(masks)))
    data = data.shuffle(len(pairs), seed=seed, reshuffle_each_iteration=True)
    data = data.map(load_local_pair, num_parallel_calls=2, deterministic=True)
    return data.repeat().batch(1).prefetch(1)


def run(args, output):
    started = time.perf_counter()
    keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not args.allow_cpu:
        raise RuntimeError("Expected the WSL GPU; stopping before training.")
    if not gpus:
        tf.config.set_visible_devices([], "GPU")
        print("CPU fallback: hiding GPUs for this process.", flush=True)
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"Devices: {gpus or 'CPU'}; input=512x1024; batch=1", flush=True)

    start_checkpoint = args.start_checkpoint.resolve()
    start_hash = sha256(start_checkpoint)
    model = keras.models.load_model(start_checkpoint, compile=False)
    expected_input = (None, IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    expected_output = (None, IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CLASSES)
    if model.input_shape != expected_input or model.output_shape != expected_output:
        raise ValueError(
            f"Expected an ungated 11-output KPV checkpoint; got "
            f"{model.input_shape} -> {model.output_shape}."
        )
    trainable_layers = {
        layer.name for layer in model.layers if layer.weights and layer.trainable
    }
    if trainable_layers != {"classifier_logits"}:
        raise ValueError(
            "The local pilot must be head-only; expected only classifier_logits "
            f"trainable, got {sorted(trainable_layers)}."
        )
    compile_pathclear(model, learning_rate=args.learning_rate)
    print(
        f"Loaded head-only checkpoint; learning_rate={args.learning_rate}; "
        f"local sampling weight={args.local_weight}",
        flush=True,
    )

    local_pairs = collect_local_pairs(
        args.local_images, args.local_masks, args.heldout_image, args.expected_pairs
    )
    city_val_images, city_val_masks = collect_pairs("val")
    city_val = cityscapes_dataset(city_val_images, city_val_masks, False, args.seed)

    kpv_val_pairs = pairs_from_split_manifest(args.split_manifest, split="validation")
    kpv_val = make_kpv_dataset(kpv_val_pairs, training=False, negative_weight=0.0)
    local_train = local_dataset(local_pairs, args.seed)
    if args.local_only:
        train_ds = local_train
        print(
            f"Training only on local pairs: {len(local_pairs)}; "
            f"Cityscapes/KPV are validation-only; held-out KPV frames={len(kpv_val_pairs)}",
            flush=True,
        )
    else:
        city_train_images, city_train_masks = collect_pairs("train")
        city_train = cityscapes_dataset(city_train_images, city_train_masks, True, args.seed)
        real_train = pairs_from_split_manifest(
            args.split_manifest, split="train", source="real"
        )
        synthetic_train = pairs_from_split_manifest(
            args.split_manifest, split="train", source="synthetic"
        )
        real_train = attach_teacher_labels(real_train, args.teacher_manifest)
        synthetic_train = attach_teacher_labels(synthetic_train, args.teacher_manifest)
        real_ds = make_kpv_dataset(
            real_train, training=True, negative_weight=args.negative_weight,
            horizon_fraction=args.horizon_fraction, seed=args.seed,
            teacher_weight=args.teacher_weight,
        )
        synthetic_ds = make_kpv_dataset(
            synthetic_train, training=True, negative_weight=args.negative_weight,
            horizon_fraction=args.horizon_fraction, seed=args.seed,
            teacher_weight=args.teacher_weight,
        )
        kpv_train = tf.data.Dataset.sample_from_datasets(
            [real_ds, synthetic_ds],
            weights=[args.real_weight, 1.0 - args.real_weight],
            rerandomize_each_iteration=True,
        )
        train_streams = [city_train, kpv_train, local_train]
        city_share = (1.0 - args.local_weight) / 2.0
        train_ds = tf.data.Dataset.sample_from_datasets(
            train_streams,
            weights=[city_share, city_share, args.local_weight],
            rerandomize_each_iteration=True,
        )
        print(
            f"Training mix: Cityscapes={city_share:.2f}, KPV={city_share:.2f}, "
            f"local={args.local_weight:.2f}; held-out KPV frames={len(kpv_val_pairs)}",
            flush=True,
        )

    steps = 3 if args.mode == "smoke" else args.steps_per_epoch
    epochs = 1 if args.mode == "smoke" else args.epochs
    if args.mode == "smoke":
        city_val = city_val.take(1)
        kpv_val = kpv_val.take(1)
    checks = Checks(output, steps * epochs)
    callbacks = [
        KpvFullFrameMetrics(kpv_val),
        CityscapesSupportedMetrics(),
        HarmonicFloodScore(cityscapes_weight=args.cityscapes_weight),
        checks,
        keras.callbacks.ModelCheckpoint(
            output / "best.keras",
            monitor=HarmonicFloodScore.NAME,
            mode="max",
            save_best_only=True,
        ),
        keras.callbacks.CSVLogger(output / "history.csv"),
    ]
    history = model.fit(
        train_ds,
        epochs=epochs,
        steps_per_epoch=steps,
        validation_data=city_val,
        callbacks=callbacks,
        verbose=2,
    )
    model.save(output / "last.keras")
    write_json(
        output / "history.json",
        {key: [float(value) for value in values] for key, values in history.history.items()},
    )
    best_checkpoint = output / "best.keras"
    if not best_checkpoint.is_file():
        raise FileNotFoundError("Training completed without saving best.keras.")
    best_model = keras.models.load_model(best_checkpoint, compile=False)
    if best_model.input_shape != expected_input or best_model.output_shape != expected_output:
        raise ValueError("Saved best checkpoint failed the 11-output reload check.")
    del best_model
    if sha256(start_checkpoint) != start_hash:
        raise AssertionError("Source KPV checkpoint changed during local fine-tuning.")
    best_epoch = int(np.argmax(history.history[HarmonicFloodScore.NAME])) + 1
    report = {
        "status": "complete",
        "mode": args.mode,
        "start_checkpoint": str(start_checkpoint),
        "start_checkpoint_sha256": start_hash,
        "best_checkpoint": str(best_checkpoint),
        "best_epoch": best_epoch,
        "completed_epochs": epochs,
        "steps_per_epoch": steps,
        "optimizer_iterations": int(model.optimizer.iterations),
        "elapsed_seconds": time.perf_counter() - started,
        "local_images": [image for image, _ in local_pairs],
        "local_masks": [mask for _, mask in local_pairs],
        "heldout_image": str(args.heldout_image.resolve()),
        "local_weight": args.local_weight,
        "local_only": args.local_only,
        "training_data": "local_only" if args.local_only else "cityscapes_kpv_local_mixed",
        "cityscapes_weight": args.cityscapes_weight,
        "learning_rate": args.learning_rate,
        "checkpoint_metric": HarmonicFloodScore.NAME,
        "best_metrics": {
            key: float(values[best_epoch - 1])
            for key, values in history.history.items()
            if key.startswith("val_")
        },
        "accuracy_on_heldout_image": None,
        "note": (
            "The local masks are training-only. Cityscapes/KPV validation monitors "
            "retention, but no local validation data selected the best checkpoint. "
            "The final-epoch checkpoint is saved separately as last.keras."
        ),
        "class_names": list(CLASS_NAMES),
    }
    write_json(output / "result.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-checkpoint", type=Path, default=DEFAULT_START)
    parser.add_argument("--local-images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--local-masks", type=Path, default=DEFAULT_MASKS)
    parser.add_argument("--heldout-image", type=Path, default=DEFAULT_HELDOUT)
    parser.add_argument("--expected-pairs", type=int, default=25)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--teacher-manifest", type=Path, default=DEFAULT_TEACHER_MANIFEST)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps-per-epoch", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Use only local masks for training; keep Cityscapes/KPV validation for monitoring.",
    )
    parser.add_argument("--local-weight", type=float, default=0.5)
    parser.add_argument("--real-weight", type=float, default=0.5)
    parser.add_argument("--negative-weight", type=float, default=0.25)
    parser.add_argument("--horizon-fraction", type=float, default=0.45)
    parser.add_argument("--teacher-weight", type=float, default=0.5)
    parser.add_argument("--cityscapes-weight", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    for name in ("local_weight", "real_weight"):
        if not 0.0 < getattr(args, name) < 1.0:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1.")
    if args.expected_pairs < 1 or args.steps_per_epoch < 1 or args.epochs < 1:
        parser.error("--expected-pairs, --steps-per-epoch, and --epochs must be positive.")
    if not 0.0 <= args.teacher_weight <= 1.0:
        parser.error("--teacher-weight must be between 0 and 1.")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty experiment: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.log").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)):
            try:
                run(args, output)
            except Exception as error:
                write_json(output / "failure.json", {"status": "failed", "error": repr(error)})
                raise


if __name__ == "__main__":
    main()
