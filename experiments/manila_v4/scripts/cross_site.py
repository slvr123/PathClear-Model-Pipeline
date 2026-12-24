"""Independent diagnostic. Fixed four-epoch classifier. No target-site training or model selection."""

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from follow import RES, L, frozen, init, mask, rgb, samples, trainable
from train import count, project, summarize, targets

torch.set_num_threads(2)
if __name__ == "__main__":
    target = targets()
    f = Path("cache/public.npy")
    if not f.exists():
        # For a clean rerun, derive the frozen 128-channel tensors directly.
        w = init()
        for k in [L + "weight", L + "bias"]:
            del w[k]
        w[L + "weight"] = torch.eye(128).reshape(128, 128, 1, 1)
        w[L + "bias"] = torch.zeros(128)
        f = Path("taps/public.npy")
        src = np.lib.format.open_memmap(f, "w+", np.float16, (378, 64, 128, 128))
        for i in range(378):
            src[i] = (
                trainable(w, *frozen(w, rgb(i)[None])).permute(0, 2, 3, 1)[0].numpy()
            )
        src.flush()
    features = np.load(f, mmap_mode="c")
    with open(RES / "cross_site.csv", "w", newline="") as out:
        wr = None
        for source, dest in [("Binondo", "Espana"), ("Espana", "Binondo")]:
            torch.manual_seed(20261220)
            ix = [
                i
                for i, r in enumerate(samples)
                if r["site"] == source and r["split"] == "train"
            ]
            test = [
                i
                for i, r in enumerate(samples)
                if r["site"] == dest and r["split"] == "test"
            ]
            x = torch.from_numpy(features[ix]).float()
            t = target[ix]
            n = t.sum((0, 1, 2))
            weight = (n.median() / n.clamp(min=1)).sqrt().clamp(0.4, 5)
            mu = x.mean((0, 1, 2))
            sd = x.std((0, 1, 2), unbiased=False).clamp(min=0.01)
            x.sub_(mu).div_(sd)
            head = torch.nn.Linear(128, 11)
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
            opt = torch.optim.Adam(head.parameters(), lr=0.003)
            for epoch in range(4):
                for j in torch.randperm(len(ix)).split(12):
                    weighted = t[j] * weight
                    loss = (
                        -(weighted * F.log_softmax(head(x[j]), dim=-1)).sum()
                        / weighted.sum()
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                c = np.zeros((11, 11), np.int64)
                for i in test:
                    z0 = (torch.from_numpy(features[i]).float() - mu) / sd
                    p = project(head(z0).permute(2, 0, 1)[None])[0]
                    c += count(mask(i), p)
                row = dict(
                    source=source,
                    held_out=dest,
                    n_training=len(ix),
                    n_test=len(test),
                    **summarize(c),
                )
                print(row, flush=True)
                if not wr:
                    wr = csv.DictWriter(out, fieldnames=list(row))
                    wr.writeheader()
                wr.writerow(row)
                out.flush()
            del x
