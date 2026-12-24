"""Validation-only sensitivity check. Changes only pixels whose winning label is road or sidewalk."""

import csv

import numpy as np
import torch
from follow import RES, frozen, mask, resize, rgb, trainable
from train import count, restore, summarize


@torch.no_grad()
def test():
    with (RES / "threshold_validation.csv").open("w", newline="") as f:
        wr = None
        for key in ["V4", "V5"]:
            w = restore(key)
            levels = np.arange(-20, 21) * 0.05
            c = np.zeros((len(levels), 11, 11), np.int64)
            for i in range(302, 339):
                if (i - 302) % 3 == 0:
                    x = torch.stack([rgb(j) for j in range(i, min(i + 3, 339))])
                    zs = resize(trainable(w, *frozen(w, x)), (512, 1024)).numpy()
                z = zs[(i - 302) % 3]
                y = mask(i)
                p = z.argmax(0)
                keep = (p <= 1) & (y < 11)
                c += count(y, p)[None]
                delta = (z[1] - z[0])[keep]
                ground = y[keep]
                for lab in np.unique(ground):
                    v = np.sort(delta[ground == lab])
                    change = v.searchsorted(levels, side="right") - v.searchsorted(
                        0, side="right"
                    )
                    c[:, lab, 0] += change
                    c[:, lab, 1] -= change
            ref = np.load(RES / (key + "_counts.npy"))[:37, :, :11].sum(0)
            print(
                key,
                "zero margin L1 difference vs 3-image batches",
                abs(c[20] - ref).sum(),
            )
            assert (
                np.array_equal(c[20].sum(1), ref.sum(1))
                and abs(c[20] - ref).sum() < 100
            )
            for i, level in enumerate(levels):
                row = dict(variant=key, margin=round(level, 2), **summarize(c[i]))
                if not wr:
                    wr = csv.DictWriter(f, fieldnames=list(row))
                    wr.writeheader()
                wr.writerow(row)
                if i % 5 == 0:
                    print(
                        key,
                        level,
                        *[round(float(value), 2) for value in list(row.values())[2:7]],
                        flush=True,
                    )


if __name__ == "__main__":
    test()
