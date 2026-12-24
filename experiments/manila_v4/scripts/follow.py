"""Train only on the original Manila v4 training split, using cached frozen activations."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from pathclear_eval import get_weights, logits, normalize

torch.set_num_threads(4)
if not __debug__:
    raise RuntimeError("Enable assertions to validate the historical data.")
ROOT = Path.cwd()
ART = ROOT / "artifacts"
RES = ROOT / "results"
CACHE = Path("taps")
CACHE.mkdir(exist_ok=True)
z = zipfile.ZipFile("original/manila.zip")
assert (
    hashlib.sha256(z.read("manifest.json")).hexdigest()
    == "2b78762990e0b3d7a191c33293a3dd5dabd4d5efe0601ced333cc3dcdec1ae2a"
)
samples = sorted(
    json.loads(z.read("manifest.json"))["samples"],
    key=lambda a: (["train", "val", "test"].index(a["split"]), a["sample_id"]),
)
assert [s["split"] for s in samples] == ["train"] * 302 + ["val"] * 37 + ["test"] * 39
G = "backbone.global_feature_extractor.out"
U = "backbone.feature_fusion."
D = "decode_head.convs."
L = "decode_head.conv_seg."


def data(i, key):
    s = samples[i]
    b = z.read(s[key])
    assert hashlib.sha256(b).hexdigest() == s[key + "_sha256"]
    return np.array(Image.open(io.BytesIO(b)))


def rgb(i):
    a = torch.from_numpy(data(i, "image")).float().permute(2, 0, 1)[None] / 255.0
    return F.interpolate(a, (512, 1024), mode="bilinear", align_corners=False)[0]


def mask(i):
    a = torch.from_numpy(data(i, "mask")).float()[None, None]
    return F.interpolate(a, (512, 1024), mode="nearest-exact")[0, 0].byte().numpy()


def init():
    w = get_weights(Path("fast.pth"), "cpu")
    h = np.load(ART / "starting_head.npz")
    w[L + "weight"] = torch.from_numpy(h["kernel"].transpose(3, 2, 0, 1).copy())
    w[L + "bias"] = torch.from_numpy(h["bias"])
    return {
        k: v.contiguous(memory_format=torch.channels_last) if v.ndim == 4 else v
        for k, v in w.items()
    }


def block(w, x, k, stride=1, depth=False, activate=True):
    v = w[k + ".conv.weight"]
    j = k + ".bn."
    x = F.conv2d(
        x, v, stride=stride, padding=v.size(2) // 2, groups=x.size(1) if depth else 1
    )
    x = F.batch_norm(
        x,
        w[j + "running_mean"],
        w[j + "running_var"],
        w[j + "weight"],
        w[j + "bias"],
        training=False,
    )
    return F.relu(x) if activate else x


def resize(x, to):
    return F.interpolate(x, size=to, mode="bilinear", align_corners=False)


def frozen(w, x):
    y = normalize(x * 255.0).contiguous(memory_format=torch.channels_last)
    p = "backbone.learning_to_downsample."
    y = block(w, y, p + "conv", 2)
    for i in [1, 2]:
        q = p + f"dsconv{i}."
        y = block(
            w, block(w, y, q + "depthwise_conv", 2, True, False), q + "pointwise_conv"
        )
    hi = y
    p = "backbone.global_feature_extractor."
    for stage, stride in enumerate([2, 2, 1], 1):
        for j in range(3):
            q = p + f"bottleneck{stage}.{j}.conv."
            a = block(w, y, q + "0")
            a = block(w, a, q + "1", stride if j == 0 else 1, True)
            a = block(w, a, q + "2", activate=False)
            y = a + y if y.shape == a.shape else a
    pp = [y]
    for i, n in enumerate([1, 2, 3, 6]):
        a = block(w, F.adaptive_avg_pool2d(y, n), p + f"ppm.{i}.1")
        pp.append(resize(a, y.shape[-2:]))
    return hi, torch.cat(pp, 1)


def trainable(w, hi, lo):
    low = block(w, lo, G)
    y = block(w, resize(low, hi.shape[-2:]), U + "dwconv", depth=True)
    y = F.relu(
        block(w, y, U + "conv_lower_res", activate=False)
        + block(w, hi, U + "conv_higher_res", activate=False)
    )
    for i in [0, 1]:
        q = D + str(i) + "."
        y = block(w, y, q + "depthwise_conv", depth=True, activate=False)
        y = block(w, y, q + "pointwise_conv")
    return F.conv2d(y, w[L + "weight"], w[L + "bias"])


def setup():
    w = init()
    hi = np.lib.format.open_memmap(
        CACHE / "high.npy", "w+", np.float16, (339, 64, 128, 64)
    )
    lo = np.lib.format.open_memmap(
        CACHE / "low.npy", "w+", np.float16, (339, 16, 32, 256)
    )
    with torch.no_grad():
        for i in range(0, 339, 4):
            ids = list(range(i, min(i + 4, 339)))
            x = torch.stack([rgb(j) for j in ids])
            a, b = frozen(w, x)
            if i == 0:
                y = resize(trainable(w, a, b), (512, 1024))
                ref = logits(normalize(x * 255.0), w)
                mae = (y - ref).abs().mean().item()
                print("Starting head verification, absolute logit MAE", mae, flush=True)
                assert mae < 0.001
            hi[i : i + len(ids)] = a.permute(0, 2, 3, 1).numpy()
            lo[i : i + len(ids)] = b.permute(0, 2, 3, 1).numpy()
            if i % 60 == 0:
                print("Frozen activations", i, flush=True)
    hi.flush()
    lo.flush()
    for split, idx in [("train", range(302)), ("val", range(302, 339))]:
        y = np.stack([mask(i) for i in idx])
        prior = Path("cache") / (split + "_gt.npy")
        if prior.exists():
            assert np.array_equal(y, np.load(prior, mmap_mode="r"))
        np.save(CACHE / (split + ".npy"), y)
    print("Verified cache complete", flush=True)


if __name__ == "__main__":
    setup()
