"""Controlled frozen-feature experiment, exactly the same 11-output protocol for each model."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

torch.set_num_threads(4)
seed = 20261220


def summarize(cm):
    t = cm.sum(1)
    p = cm.sum(0)[: len(t)]
    d = np.diag(cm)
    div = t + p - d
    iou = np.divide(100.0 * d, div, out=np.full(len(t), np.nan), where=div > 0)
    return [
        np.nanmean(iou[:7]),
        np.nanmean(iou),
        100 * cm[0, 1] / t[0],
        100 * cm[1, 0] / t[1],
        *iou,
    ]


def target():
    labels = np.load("cache/train_gt.npy", mmap_mode="r")
    # Count ground-truth pixels in each 8 x 8 region. Omit 255 entirely.
    yy = np.empty((302, 8192, 11), np.float32)
    cell = (np.arange(512)[:, None] // 8 * 128 + np.arange(1024)[None, :] // 8) * 12
    for i, y in enumerate(labels):
        yy[i] = np.bincount(
            (cell + np.minimum(y, 11)).ravel(), minlength=8192 * 12
        ).reshape(8192, 12)[:, :11]
    t = torch.from_numpy(yy)
    n = t.sum((0, 1))
    weights = (n.median() / n.clamp(min=1)).sqrt().clamp(0.4, 5.0)
    print("weights", weights, flush=True)
    return t * weights


def val_score(x, y, head):
    with torch.no_grad():
        cm = np.zeros((11, 11), np.int64)
        for q in range(0, len(y), 4):
            logits = head(x[q : q + 4]).reshape(-1, 64, 128, 11).permute(0, 3, 1, 2)
            p = (
                F.interpolate(
                    logits, size=(512, 1024), mode="bilinear", align_corners=False
                )
                .permute(0, 2, 3, 1)
                .contiguous()
                .numpy()
                .argmax(-1)
            )
            a = y[q : q + 4]
            cm += np.bincount((np.minimum(a, 11) * 11 + p).ravel(), minlength=132)[
                :121
            ].reshape(11, 11)
        return summarize(cm)


def fit(name, t):
    if not Path("cache/" + name + "_head.npz").exists():
        raise FileNotFoundError("Run features.py first")
    torch.manual_seed(seed)
    x = torch.tensor(
        np.load("cache/" + name + ".npy", mmap_mode="c")[:339].reshape(339, -1, 128),
        dtype=torch.float32,
    )
    mu = x[:302].mean((0, 1))
    sd = x[:302].std((0, 1), unbiased=False).clamp(min=0.01)
    x.sub_(mu).div_(sd)
    head = torch.nn.Linear(128, 11)
    torch.nn.init.zeros_(head.bias)
    torch.nn.init.zeros_(head.weight)
    opt = torch.optim.Adam(head.parameters(), lr=0.003)
    val = np.load("cache/val_gt.npy")
    best = -1
    with open("out/" + name + "_history.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "epoch",
                "train_loss",
                "miou7",
                "miou11",
                "road_as_sidewalk",
                "sidewalk_as_road",
            ]
            + ["iou_" + str(i) for i in range(11)]
        )
        for epoch in range(1, 17):
            num = den = 0
            for ix in torch.randperm(302).split(12):
                pred = head(x[ix])
                y = t[ix]
                loss = -(y * F.log_softmax(pred, dim=-1)).sum()
                count = y.sum()
                num += loss.item()
                den += count.item()
                opt.zero_grad()
                (loss / count).backward()
                opt.step()
            line = [epoch, num / den]
            if epoch in [1, 4, 8, 12, 16]:
                metrics = val_score(x[302:], val, head)
                line += metrics
                if metrics[1] > best:
                    best = metrics[1]
                    kernel = (head.weight.detach() / sd).T
                    bias = head.bias.detach() - mu @ kernel
                    np.savez(
                        "out/" + name + "_tuned.npz",
                        kernel=kernel.numpy().reshape(1, 1, 128, 11),
                        bias=bias.numpy(),
                        epoch=epoch,
                    )
            print(name, np.round(line[:6], 4), flush=True)
            w.writerow(line)
            fh.flush()


if __name__ == "__main__":
    t = target()
    for n in ["public", "adapted"]:
        fit(n, t)
    print("Finished", flush=True)
