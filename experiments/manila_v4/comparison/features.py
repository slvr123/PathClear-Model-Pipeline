import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras

from model_defs import models

if not __debug__:
    raise RuntimeError("Enable assertions for data verification.")
z = zipfile.ZipFile("original/manila.zip")
assert (
    hashlib.sha256(z.read("manifest.json")).hexdigest()
    == "2b78762990e0b3d7a191c33293a3dd5dabd4d5efe0601ced333cc3dcdec1ae2a"
)
items = sorted(
    json.loads(z.read("manifest.json"))["samples"],
    key=lambda a: (["train", "val", "test"].index(a["split"]), a["sample_id"]),
)
assert [s["split"] for s in items] == ["train"] * 302 + ["val"] * 37 + ["test"] * 39


def rgb(row):
    a = np.asarray(Image.open(io.BytesIO(z.read(row["image"]))).convert("RGB"))
    return tf.image.resize(
        tf.cast(a, tf.float32) / 255.0, (512, 1024), method="bilinear"
    )


def gt(row):
    a = np.asarray(Image.open(io.BytesIO(z.read(row["mask"]))))
    return tf.image.resize(a[:, :, None], (512, 1024), method="nearest").numpy()[
        :, :, 0
    ]


def load(name):
    path, sha = models[name]
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
    return keras.models.load_model(path, compile=False)


if __name__ == "__main__":
    Path("cache").mkdir(exist_ok=True)
    for part in ["train", "val", "test"]:
        sub = [a for a in items if a["split"] == part]
        np.save(f"cache/{part}_gt.npy", np.stack([gt(a) for a in sub]))
    for name in ["public", "adapted"]:
        model = load(name)
        cl = model.get_layer("classifier_logits")
        print(name, cl.input.shape, flush=True)
        trunk = keras.Model(model.input, cl.input)
        predict = tf.function(
            lambda x, model=trunk: model(x, training=False),
            autograph=False,
            reduce_retracing=True,
        )
        f = np.lib.format.open_memmap(
            "cache/" + name + ".npy",
            mode="w+",
            dtype="float16",
            shape=(len(items), 64, 128, 128),
        )
        for i in range(0, len(items), 3):
            x = tf.stack([rgb(r) for r in items[i : i + 3]])
            a = predict(x).numpy()
            f[i : i + len(a)] = a
            if i % 60 == 0:
                print(name, i, flush=True)
        f.flush()
        np.savez(f"cache/{name}_head.npz", *cl.get_weights())
        print(name, "done", flush=True)
