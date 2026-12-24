"""Select using the validation rule in train.py. Run once after locked selection."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from follow import CACHE, RES, frozen, mask, rgb, samples, trainable
from PIL import Image
from train import NAMES, project, restore, summarize

from pathclear_eval import get_weights


@torch.no_grad()
def measure():
    sel = json.loads((RES / "selection.json").read_text())
    best = sel["selection"]["variant"]
    weights = {key: restore(key) for key in ["V2", "V3", "V4", "V5"]}
    base = get_weights(Path("fast.pth"), "cpu")
    entries = {k: [] for k in ["V1", *weights]}
    errors = []
    for i in range(302, 378, 3):
        ids = list(range(i, min(i + 3, 378)))
        x = torch.stack([rgb(j) for j in ids])
        a, b = frozen(base, x)
        pred = {}
        s = project(trainable(base, a, b))
        from pathclear_eval import MAP

        pred["V1"] = np.where(MAP[s] == 7, 11, MAP[s])
        for k, w in weights.items():
            pred[k] = project(trainable(w, a, b))
        for j, idx in enumerate(ids):
            y = mask(idx)
            for key, matrices in entries.items():
                c = np.bincount(
                    (np.minimum(y, 11) * 12 + pred[key][j]).ravel(), minlength=144
                ).reshape(12, 12)[:11]
                matrices.append(c)
            if idx < 339:
                alias = samples[idx]["alias"]
                Image.fromarray(pred[best][j].astype("uint8")).save(
                    CACHE / (alias + "_candidate.png")
                )
                errors.append(
                    (
                        alias,
                        samples[idx]["image"],
                        int((y == 0).sum()),
                        int(entries["V2"][-1][0, 1]),
                        int(entries[best][-1][0, 1]),
                        int(entries[best][-1][1, 0]),
                    )
                )
        print("evaluated", ids[-1], flush=True)
    with open(RES / "review_queue.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "alias",
                "image",
                "road_pixels",
                "V2_road_as_sidewalk",
                "selected_road_as_sidewalk",
                "selected_sidewalk_as_road",
            ]
        )
        w.writerows(sorted(errors, key=lambda x: -x[4]))
    with open(RES / "metrics.csv", "w", newline="") as fh:
        wr = None
        for key, cc in entries.items():
            a = np.stack(cc)
            np.save(RES / (key + "_counts.npy"), a)
            assert a[:37, :7].sum() == 10511835 and a[37:, :7].sum() == 10476871
            for split in ["val", "test"]:
                for site in ["all", "Binondo", "Espana"]:
                    ix = [
                        j
                        for j, s in enumerate(samples[302:])
                        if s["split"] == split and (site == "all" or s["site"] == site)
                    ]
                    c = a[ix].sum(0)
                    rec = summarize(c)
                    if key == "V1":
                        rec["miou11"] = rec["score"] = ""
                        for label in NAMES:
                            rec[label] = ""
                    row = dict(
                        variant=key,
                        split=split,
                        site=site,
                        images=len(ix),
                        n_road=int(c[0].sum()),
                        n_road_as_sidewalk=int(c[0, 1]),
                        **rec,
                    )
                    if not wr:
                        wr = csv.DictWriter(fh, fieldnames=list(row))
                        wr.writeheader()
                    wr.writerow(row)
                    if site == "all":
                        print(
                            key,
                            split,
                            rec["miou7"],
                            rec["miou11"],
                            rec["road_as_sidewalk"],
                            rec["sidewalk_as_road"],
                            flush=True,
                        )
    # Compare the pre-existing local model with the independent archived Keras run.
    assert (
        abs(summarize(np.stack(entries["V2"])[37:].sum(0))["miou11"] - 31.26008) < 0.02
    )
    print("Metrics complete", flush=True)


if __name__ == "__main__":
    measure()
