import csv
from pathlib import Path

import numpy as np
import tensorflow as tf
from pathclear_taxonomy import CLASS_NAMES, remap_cityscapes_train_ids
from PIL import Image
from tensorflow import keras

from features import gt, items, load, rgb

names = list(CLASS_NAMES) + ["Background"]


def metrics(cm, n):
    a = cm[:n]
    v = np.diag(a)
    t = a.sum(1)
    p = a.sum(0)[:n]
    iou = np.divide(100.0 * v, t + p - v, out=np.full(n, np.nan), where=(t + p - v) > 0)
    return [
        int(t.sum()),
        np.nanmean(iou),
        100 * v.sum() / t.sum(),
        100 * a[0, 1] / t[0],
        100 * a[1, 0] / t[1],
        *iou,
    ]


def tuned_model(key):
    basename = key.split("_")[0]
    weights = np.load(f"out/{basename}_tuned.npz")
    base = load(basename)
    classifier = keras.layers.Conv2D(11, 1, name="manila_logits")
    logits = classifier(base.get_layer("classifier_logits").input)
    classifier.set_weights([weights["kernel"], weights["bias"]])
    result = keras.Model(
        base.input,
        keras.layers.Resizing(
            512, 1024, interpolation="bilinear", name="resize_logits"
        )(logits),
        name=key,
    )
    for layer in result.layers:
        layer.trainable = layer.name == "manila_logits"
    result.save("out/" + key + ".keras")
    return keras.models.load_model("out/" + key + ".keras", compile=False)


def run(name):
    tuned = name.endswith("_manila")
    net = tuned_model(name) if tuned else load(name)
    fn = tf.function(
        lambda x: net(x, training=False), autograph=False, reduce_retracing=True
    )
    sub = items[302:]
    cms = []
    for i in range(0, len(sub), 2):
        rows = sub[i : i + 2]
        result = fn(tf.stack([rgb(a) for a in rows])).numpy()
        assert np.isfinite(result).all()
        for a, y in zip(rows, result):
            pred = y.argmax(-1).astype("uint8")
            if not tuned and name != "adapted":
                pred = remap_cityscapes_train_ids(pred)
            target = gt(a)
            cm = np.bincount(
                (
                    np.minimum(target, 11).astype("int32") * 12 + np.minimum(pred, 11)
                ).ravel(),
                minlength=144,
            ).reshape(12, 12)[:11]
            cms.append(cm)
            if tuned or name != "original":
                Image.fromarray(pred).save(f"out/development/{a['alias']}_{name}.png")
    cms = np.stack(cms)
    np.save(f"out/{name}_counts.npy", cms)
    return cms


if __name__ == "__main__":
    Path("out/development").mkdir(exist_ok=True)
    with open("out/manila_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "model",
                "split",
                "site",
                "frames",
                "classes",
                "valid_pixels",
                "miou_pct",
                "accuracy_pct",
                "road_as_sidewalk_pct",
                "sidewalk_as_road_pct",
            ]
            + names
        )
        for key in ["original", "adapted", "public", "public_manila", "adapted_manila"]:
            cms = run(key)
            for split in ["val", "test"]:
                for site in ["combined", "Binondo", "Espana"]:
                    sel = [
                        i
                        for i, a in enumerate(items[302:])
                        if a["split"] == split
                        and (site == "combined" or site == a["site"])
                    ]
                    assert sel
                    c = cms[sel].sum(0)
                    for n in [7, 11] if key.endswith("manila") else [7]:
                        m = metrics(c, n)
                        w.writerow(
                            [key, split, site, len(sel), n, *m, *([""] * (11 - n))]
                        )
                        if site == "combined":
                            print(key, split, n, np.round(m, 3), flush=True)
            fh.flush()
    print("Completed")
