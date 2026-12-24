"""PathClear Fast-SCNN evaluation, Cityscapes val only. No training or writes to the dataset.
Windows example: py -3.11 pathclear_eval.py
Requires PyTorch >=2.6, Pillow and numpy. See python pathclear_eval.py --help.
Reference model and training log:
https://github.com/open-mmlab/mmsegmentation/tree/main/configs/fastscnn
Mapping and reference protocol:
https://github.com/slvr123/PathClear-Model-Pipeline/blob/main/scripts/compare_pathclear_histories.py
"""

import argparse
import hashlib
import io
import json
import os
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

URL = "https://download.openmmlab.com/mmsegmentation/v0.5/fast_scnn/fast_scnn_lr0.12_8x4_160k_cityscapes/fast_scnn_lr0.12_8x4_160k_cityscapes_20210630_164853-0cec9937.pth"
SHA = "0cec993755ce92b50d12d7325655691316ab9e6745bfec61dc8cac1f57604944"
NAMES = ["Road", "Sidewalk", "Person", "Vehicle", "Boundary", "Obstacle", "Vegetation"]
SOURCE = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]
# 7 here is an error bin for out-of-taxonomy predictions, never an eighth true class.
MAP = np.array([0, 1, 7, 4, 4, 5, 5, 5, 6, 7, 7, 2, 2, 3, 3, 3, 3, 3, 3])
SUPPORT = [
    86275407,
    12378921,
    50164814,
    1678646,
    1879656,
    3389259,
    453142,
    1526107,
    39624176,
    1904562,
    7659384,
    2971328,
    492514,
    14929285,
    689717,
    890984,
    258022,
    182206,
    1624350,
]
BASE = [94.47, 62.83, 48.78, 81.47, 34.56, 31.94, 89.66]
ADAPTED = [94.64, 64.52, 55.43, 82.97, 36.62, 54.37, 91.64]


def get_weights(path, device):
    if path:
        data = path.read_bytes()
    else:
        print("Downloading the 6 MB OpenMMLab checkpoint...")
        with urlopen(URL, timeout=90) as response:
            data = response.read(6100000)
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected checkpoint. Verify the download.")
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if list(obj["meta"]["CLASSES"]) != SOURCE:
        raise ValueError("Unexpected class ordering")
    return {
        k: v.to(device)
        for k, v in obj["state_dict"].items()
        if not k.startswith("auxiliary_head")
    }


def logits(x, weights):
    """Inference for the pinned Fast-SCNN checkpoint only. No MMCV build required."""

    def resize(y, target):
        return F.interpolate(
            y, size=target.shape[-2:], mode="bilinear", align_corners=False
        )

    def block(y, prefix, stride=1, depth=False, relu=True):
        w = weights[prefix + ".conv.weight"]
        y = F.conv2d(
            y,
            w,
            stride=stride,
            padding=w.size(2) // 2,
            groups=y.size(1) if depth else 1,
        )
        key = prefix + ".bn."
        y = F.batch_norm(
            y,
            weights[key + "running_mean"],
            weights[key + "running_var"],
            weights[key + "weight"],
            weights[key + "bias"],
            training=False,
        )
        return F.relu(y) if relu else y

    p = "backbone.learning_to_downsample."
    y = block(x, p + "conv", 2)
    for i in [1, 2]:
        stem = p + f"dsconv{i}."
        y = block(y, stem + "depthwise_conv", 2, depth=True, relu=False)
        y = block(y, stem + "pointwise_conv")
    high = y
    p = "backbone.global_feature_extractor."
    for stage, stride in enumerate([2, 2, 1], 1):
        for j in range(3):
            stem = p + f"bottleneck{stage}.{j}.conv."
            shortcut = y
            y = block(y, stem + "0")
            y = block(y, stem + "1", stride if j == 0 else 1, depth=True)
            y = block(y, stem + "2", relu=False)
            if y.shape == shortcut.shape:
                y = y + shortcut
    features = [y]
    for i, s in enumerate((1, 2, 3, 6)):
        z = block(F.adaptive_avg_pool2d(y, s), p + f"ppm.{i}.1")
        features.append(resize(z, y))
    y = block(torch.cat(features, dim=1), p + "out")
    p = "backbone.feature_fusion."
    y = block(resize(y, high), p + "dwconv", depth=True)
    y = F.relu(
        block(y, p + "conv_lower_res", relu=False)
        + block(high, p + "conv_higher_res", relu=False)
    )
    for i in [0, 1]:
        stem = f"decode_head.convs.{i}."
        y = block(y, stem + "depthwise_conv", depth=True, relu=False)
        y = block(y, stem + "pointwise_conv")
    return resize(
        F.conv2d(
            y,
            weights["decode_head.conv_seg.weight"],
            weights["decode_head.conv_seg.bias"],
        ),
        x,
    )


def merge(matrix):
    result = np.zeros((8, 8), dtype=np.int64)
    np.add.at(result, (MAP[:, None], MAP[None, :]), matrix)
    return result[:7]


def scores(cm):
    support = cm.sum(1)
    correct = np.diag(cm)
    predicted = cm.sum(0)[: len(support)]
    return {
        "miou_pct": float(100 * np.mean(correct / (support + predicted - correct))),
        "per_class_iou_pct": (100 * correct / (support + predicted - correct)).tolist(),
        "accuracy_pct": float(100 * correct.sum() / support.sum()),
        "dice_pct": float(100 * np.mean(2 * correct / (support + predicted))),
        "count": int(support.sum()),
    }


def read_pair(rgb, mask, device):
    with Image.open(rgb) as im:
        a = np.array(im.convert("RGB"))
    with Image.open(mask) as im:
        b = np.array(im)
    if a.shape != (1024, 2048, 3) or b.shape != (1024, 2048):
        raise ValueError(
            f"Expected native Cityscapes images and single-channel masks at {rgb}"
        )
    # Match TF bilinear RGB and half-pixel nearest-neighbor masks at exact 2x downsampling.
    truth = b[1::2, 1::2].astype(np.int64)
    if not np.all((truth == 255) | ((truth >= 0) & (truth < 19))):
        raise ValueError(f"Expected labelTrainIds, not raw labelIds, at {mask}")
    x = torch.from_numpy(a).to(device, dtype=torch.float32).permute(2, 0, 1)[None]
    x = F.interpolate(x, size=(512, 1024), mode="bilinear", align_corners=False)
    return x, truth


def normalize(x):
    return (
        x - x.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
    ) / x.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]


def pairs_for(root):
    rgbs = sorted((root / "leftImg8bit" / "val").glob("*/*_leftImg8bit.png"))
    if len(rgbs) != 500:
        raise ValueError(
            f"Found {len(rgbs)} validation RGB images under {root}. Expected 500. Use --root PATH."
        )
    pairs = []
    for rgb in rgbs:
        mask = (
            root
            / "gtFine"
            / "val"
            / rgb.parent.name
            / rgb.name.replace("_leftImg8bit.png", "_gtFine_labelTrainIds.png")
        )
        if not mask.is_file():
            raise FileNotFoundError(mask)
        pairs.append((rgb, mask))
    return pairs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default = (
        "C:/datasets/cityscapes" if os.name == "nt" else "/mnt/c/datasets/cityscapes"
    )
    parser.add_argument(
        "--root", type=Path, default=os.getenv("CITYSCAPES_ROOT", default)
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Local copy of the pinned OpenMMLab .pth (optional)",
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    pairs = pairs_for(args.root)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    else:
        torch.backends.cudnn.allow_tf32 = False
    weights = get_weights(args.checkpoint, device)
    cm = np.zeros((19, 19), np.int64)
    for i, (rgb, mask) in enumerate(pairs, 1):
        x, truth = read_pair(rgb, mask, device)
        y = logits(normalize(x), weights)
        if not torch.isfinite(y).all():
            raise ValueError(f"Non-finite logits for {rgb}")
        pred = y.argmax(1)[0].cpu().numpy()
        keep = truth != 255
        cm += np.bincount(19 * truth[keep] + pred[keep], minlength=361).reshape(19, 19)
        if i % 25 == 0 or i == 1:
            print(f"{i}/500 on {device}", flush=True)
    mapped = merge(cm)
    if cm.sum(1).tolist() != SUPPORT or mapped.sum() != 169243720:
        raise ValueError(
            "Ground-truth support differs from epoch 19. Do not compare scores."
        )
    res = scores(mapped)
    print("PathClear IoU (%)       Original  Adapted  Public")
    for name, a, b, c in zip(NAMES, BASE, ADAPTED, res["per_class_iou_pct"]):
        print(f"{name:<23} {a:7.2f} {b:8.2f} {c:7.2f}")
    m = res["miou_pct"]
    print(f"Seven-class mIoU (%)      63.39    68.60 {m:7.2f}")
    print(
        f"Change vs remapped baseline {m - 63.39:+.2f} pp, vs adapted {m - 68.60:+.2f} pp"
    )
    res["road_as_sidewalk_pct"] = float(100 * mapped[0, 1] / mapped[0].sum())
    res["sidewalk_as_road_pct"] = float(100 * mapped[1, 0] / mapped[1].sum())
    print(f"Road as sidewalk {res['road_as_sidewalk_pct']:.3f}% (adapted 1.65%)")
    print(f"Sidewalk as road {res['sidewalk_as_road_pct']:.3f}% (adapted 17.36%)")
    report = {
        "checkpoint": URL,
        "sha256": SHA,
        "torch": str(torch.__version__),
        "device": device,
        "split": "Cityscapes val",
        "images": 500,
        "width": 1024,
        "height": 512,
        "method": "Argmax then merge. Last column is unsupported predictions on valid labels.",
        "source_labels": SOURCE,
        "pathclear_labels": NAMES,
        "class_map": MAP.tolist(),
        "source": scores(cm),
        "pathclear": res,
        "source_counts": cm.tolist(),
        "pathclear_counts": mapped.tolist(),
        "delta_pp_vs_63_39": m - 63.39,
        "delta_pp_vs_68_60": m - 68.60,
    }
    dest = Path.cwd() / datetime.now().strftime(
        "PathClear_FastSCNN_%Y%m%d_%H%M%S_%f.json"
    )
    with dest.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print(f"Saved {dest}")


if __name__ == "__main__":
    main()
