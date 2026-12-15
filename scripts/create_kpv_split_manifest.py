"""Create a deterministic, source-video-grouped KPV split manifest."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re

from dataset_config import KAGGLE_CROSSWALK_ROOT


_REAL_CLIP_PATTERN = re.compile(
    r"^(?P<clip>.+?\.mp4)_\d+(?:\s*\(Custom\))?$",
    flags=re.IGNORECASE,
)
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _relative(path, root):
    return path.resolve().relative_to(root.resolve()).as_posix()


def _real_pairs(root):
    pairs = []
    for image_dir in sorted((root / "Real-world dataset").glob("*/images")):
        weather = image_dir.parent.name
        mask_dir = image_dir.parent / "masks"
        masks_by_name = {
            path.name.casefold(): path
            for path in mask_dir.iterdir()
            if path.is_file()
        }
        for image in sorted(image_dir.iterdir()):
            if not image.is_file() or image.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            match = _REAL_CLIP_PATTERN.match(image.stem)
            if match is None:
                raise ValueError(f"Cannot determine source video from real KPV image: {image}")
            mask_name = f"{image.stem}_mask{image.suffix}".casefold()
            mask = masks_by_name.get(mask_name)
            if mask is None:
                raise FileNotFoundError(f"Missing KPV mask for image: {image}")
            pairs.append({
                "image": _relative(image, root),
                "mask": _relative(mask, root),
                "source": "real",
                "weather": weather,
                "source_group": match.group("clip").casefold(),
            })
    if not pairs:
        raise FileNotFoundError(f"No real KPV image/mask pairs found under {root}.")
    return pairs


def _synthetic_pairs(root):
    pairs = []
    for image_dir in sorted((root / "Synthetic dataset").glob("*/images")):
        weather = image_dir.parent.name
        mask_dir = image_dir.parent / "masks"
        masks_by_name = {
            path.name.casefold(): path
            for path in mask_dir.iterdir()
            if path.is_file()
        }
        for image in sorted(image_dir.iterdir()):
            if not image.is_file() or image.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            mask_name = f"{image.stem}_mask{image.suffix}".casefold()
            mask = masks_by_name.get(mask_name)
            if mask is None:
                raise FileNotFoundError(f"Missing synthetic KPV mask for image: {image}")
            pairs.append({
                "image": _relative(image, root),
                "mask": _relative(mask, root),
                "source": "synthetic",
                "weather": weather,
                "source_group": image.stem,
            })
    if not pairs:
        raise FileNotFoundError(f"No synthetic KPV image/mask pairs found under {root}.")
    return pairs


def _allocate_weather_targets(image_counts, validation_total):
    total = sum(image_counts.values())
    if validation_total <= 0 or validation_total >= total:
        raise ValueError("Validation target must be between zero and the real-image total.")
    exact = {weather: validation_total * count / total
             for weather, count in image_counts.items()}
    targets = {weather: math.floor(value) for weather, value in exact.items()}
    remaining = validation_total - sum(targets.values())
    order = sorted(image_counts, key=lambda weather: (
        -(exact[weather] - targets[weather]), weather
    ))
    for weather in order[:remaining]:
        targets[weather] += 1
    return targets


def _choose_groups(groups, target, seed):
    """Choose whole source groups that sum exactly to the requested image count."""
    candidates = list(sorted(groups.items()))
    random.Random(seed).shuffle(candidates)
    reachable = {0: ()}
    for group_id, items in candidates:
        weight = len(items)
        for total in sorted(tuple(reachable), reverse=True):
            new_total = total + weight
            if new_total <= target and new_total not in reachable:
                reachable[new_total] = reachable[total] + (group_id,)
    if target not in reachable:
        sizes = sorted({len(items) for items in groups.values()})
        raise ValueError(
            f"Cannot select exactly {target} validation frames from whole source-video "
            f"groups (available group sizes: {sizes})."
        )
    return set(reachable[target])


def build_split_manifest(root, validation_real=58, seed=42):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"KPV dataset root not found: {root}")
    real = _real_pairs(root)
    synthetic = _synthetic_pairs(root)

    groups_by_weather = defaultdict(lambda: defaultdict(list))
    for item in real:
        groups_by_weather[item["weather"]][item["source_group"]].append(item)

    group_weather = {}
    for weather, groups in groups_by_weather.items():
        for group_id in groups:
            previous = group_weather.setdefault(group_id, weather)
            if previous != weather:
                raise ValueError(
                    f"Source video {group_id!r} appears in multiple weather folders."
                )

    real_counts = {
        weather: sum(len(items) for items in groups.values())
        for weather, groups in groups_by_weather.items()
    }
    weather_targets = _allocate_weather_targets(real_counts, validation_real)
    validation_groups = set()
    for weather, groups in sorted(groups_by_weather.items()):
        validation_groups.update(
            _choose_groups(groups, weather_targets[weather], seed + sum(map(ord, weather)))
        )

    items = []
    for item in real:
        items.append({
            "image": item["image"],
            "mask": item["mask"],
            "split": "validation" if item["source_group"] in validation_groups else "train",
            "source": item["source"],
            "weather": item["weather"],
            "source_group": item["source_group"],
        })
    for item in synthetic:
        items.append({
            "image": item["image"],
            "mask": item["mask"],
            "split": "train",
            "source": item["source"],
            "weather": item["weather"],
            "source_group": item["source_group"],
        })
    items.sort(key=lambda item: (item["source"], item["weather"], item["image"]))

    return {
        "schema_version": 1,
        "dataset_root": str(root),
        "split_method": "real frames held out by source video; synthetic frames train-only",
        "seed": seed,
        "real_validation_target": validation_real,
        "real_validation_actual": sum(
            item["source"] == "real" and item["split"] == "validation" for item in items
        ),
        "real_validation_by_weather": weather_targets,
        "real_train": sum(item["source"] == "real" and item["split"] == "train"
                          for item in items),
        "synthetic_train": sum(item["source"] == "synthetic" for item in items),
        "items": items,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=KAGGLE_CROSSWALK_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validation-real", type=int, default=58)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output or args.root / "crosswalk_split.json"
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing split manifest: {output}")
    manifest = build_split_manifest(args.root, args.validation_real, args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items() if key != "items"}, indent=2))
    print(f"Saved split manifest: {output}")


if __name__ == "__main__":
    main()
