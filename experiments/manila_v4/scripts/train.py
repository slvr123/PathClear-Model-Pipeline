import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from follow import ART, CACHE, RES, D, G, L, U, init, resize, trainable

NAMES = [
    "road",
    "sidewalk",
    "person",
    "vehicle",
    "boundary",
    "obstacle",
    "vegetation",
    "stairs",
    "crosswalk",
    "uneven",
    "background",
]


def summarize(c):
    def miou(n):
        a = c[:n, :]
        t = a.sum(1)
        p = a.sum(0)[:n]
        d = np.diag(a)
        with np.errstate(invalid="ignore", divide="ignore"):
            return 100 * d / (t + p - d)

    t = c.sum(1)
    i = miou(11)
    a = 100 * c[0, 1] / t[0]
    b = 100 * c[1, 0] / t[1]
    return dict(
        miou7=np.nanmean(miou(7)),
        miou11=np.nanmean(i),
        road_as_sidewalk=a,
        sidewalk_as_road=b,
        sidewalk_recall=100 * c[1, 1] / t[1],
        road_recall=100 * c[0, 0] / t[0],
        score=np.nanmean(i) - 0.5 * a - 0.1 * b,
        **dict(zip(NAMES, i)),
    )


def project(y):
    return resize(y, (512, 1024)).permute(0, 2, 3, 1).contiguous().numpy().argmax(-1)


def count(gt, pred):
    return np.bincount((np.minimum(gt, 11) * 11 + pred).ravel(), minlength=132)[
        :121
    ].reshape(11, 11)


def activations():
    return [
        torch.from_numpy(np.load(CACHE / (x + ".npy"), mmap_mode="c"))
        for x in ["high", "low"]
    ]


def get(x, ix):
    return [a[ix].float().permute(0, 3, 1, 2) for a in x]


def targets():
    labels = np.load(CACHE / "train.npy", mmap_mode="r")
    t = np.empty((302, 64, 128, 11), np.float32)
    base = (np.arange(512)[:, None] // 8 * 128 + np.arange(1024)[None, :] // 8) * 12
    for i, y in enumerate(labels):
        t[i] = np.bincount(
            (base + np.minimum(y, 11)).ravel(), minlength=8192 * 12
        ).reshape(64, 128, 12)[:, :, :11]
    return torch.from_numpy(t)


@torch.no_grad()
def validate(w, x, gt):
    c = np.zeros((11, 11), np.int64)
    for j in range(0, 37, 4):
        y = trainable(w, *get(x, slice(302 + j, min(302 + j + 4, 339))))
        c += count(gt[j : j + 4], project(y))
    return summarize(c)


def fit(key, x, t, truth):
    torch.manual_seed(20261220)
    w = init()
    groups = [([U, D], 0.00016), ([L], 0.0005)]
    if key != "V3":
        groups.append(([G], 0.00004))
    params = []
    keys = []
    for prefixes, lr in groups:
        ks = [
            k
            for k in w
            if k.startswith(tuple(prefixes))
            and k.endswith(
                (
                    "conv.weight",
                    "bn.weight",
                    "bn.bias",
                    "conv_seg.weight",
                    "conv_seg.bias",
                )
            )
        ]
        assert ks
        keys.extend(ks)
        params.append({"params": [w[k].requires_grad_() for k in ks], "lr": lr})
    opt = torch.optim.Adam(params)
    n = t.sum((0, 1, 2))
    weight = (n.median() / n).sqrt().clamp(0.4, 12 if key == "V5" else 5)
    runs = []
    best = -np.inf
    for epoch in range(1, 5):
        tic = time.monotonic()
        for j, ix in enumerate(torch.randperm(302).split(6)):
            y = trainable(w, *get(x, ix)).permute(0, 2, 3, 1)
            truth_cells = t[ix]
            weighted = truth_cells * weight
            lp = F.log_softmax(y, dim=-1)
            loss = -(weighted * lp).sum()
            if key == "V5":
                # Additional loss only on the sidewalk probability in true road regions.
                loss = (
                    loss
                    - 2
                    * (
                        weighted[..., 0]
                        * torch.log1p(-lp[..., 1].exp().clamp(max=0.99999))
                    ).sum()
                )
            loss = loss / weighted.sum()
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w[k] for k in keys], 5.0)
            opt.step()
            if j in (0, 25):
                print(key, epoch, j, round(time.monotonic() - tic, 2), flush=True)
        metrics = validate(w, x, truth)
        if metrics["score"] > best:
            best = metrics["score"]
            np.savez(
                ART / (key + ".npz"),
                **{k: w[k].detach().cpu().numpy() for k in keys},
                epoch=epoch,
            )
        runs.append(dict(variant=key, epoch=epoch, **metrics))
        with open(RES / (key + "_validation.csv"), "w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(runs[0]))
            writer.writeheader()
            writer.writerows(runs)
        print(
            "Validation",
            key,
            epoch,
            {k: round(float(v), 3) for k, v in list(metrics.items())[:7]},
            flush=True,
        )
    return max(runs, key=lambda a: a["score"])


def restore(key):
    w = init()
    if key != "V2":
        data = np.load(ART / (key + ".npz"))
        for k in data.files:
            if k == "epoch":
                continue
            assert data[k].shape == w[k].shape
            w[k] = torch.from_numpy(data[k])
    return w


if __name__ == "__main__":
    x = activations()
    t = targets()
    truth = np.load(CACHE / "val.npy")
    base = dict(variant="V2", epoch=4, **validate(init(), x, truth))
    print("Reproduced V2", base, flush=True)
    assert abs(base["miou11"] - 31.188) < 0.03
    best = [base]
    for key in ["V3", "V4", "V5"]:
        best.append(fit(key, x, t, truth))
    selected = max(best, key=lambda a: a["score"])
    (RES / "selection.json").write_text(
        json.dumps({"candidates": best, "selection": selected}, indent=2)
    )
    print("Selection", selected, flush=True)
