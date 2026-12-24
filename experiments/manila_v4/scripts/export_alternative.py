"""Export the higher-recall comparator, check original logits and measure host-only runtime."""

import csv
import time

import numpy as np
import torch
from follow import ART, CACHE, RES, frozen, mask, resize, rgb, samples, trainable
from PIL import Image
from train import count, project, restore, summarize

from convert_fastscnn import build, keras, tf

torch.set_num_threads(3)
key = "V4"
w = restore(key)
with torch.no_grad():
    for i in range(302, 339):
        x = rgb(i)[None]
        pred = project(trainable(w, *frozen(w, x)))[0]
        Image.fromarray(pred.astype("uint8")).save(
            CACHE / (samples[i]["alias"] + "_v4.png")
        )
model = build(w)
model.trainable = False
model.save(ART / (key + ".keras"))
model = keras.models.load_model(ART / (key + ".keras"), compile=False)


def input_array(j):
    return rgb(j).permute(1, 2, 0).contiguous().numpy()[None]


for i in [302, 316, 338]:
    x = rgb(i)[None]
    a = resize(trainable(w, *frozen(w, x)), (512, 1024)).permute(0, 2, 3, 1).numpy()
    b = model(input_array(i), training=False).numpy()
    agreement = (a.argmax(-1) == b.argmax(-1)).mean()
    print("Check Keras vs PyTorch", i, agreement, abs(a - b).mean(), flush=True)
    assert agreement > 0.9999 and abs(a - b).mean() < 0.001


def calibrate():
    for j in np.linspace(0, 301, 40, dtype=int):
        yield [input_array(j)]


def convert(tag):
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    if tag != "fp32":
        c.optimizations = [tf.lite.Optimize.DEFAULT]
    if tag == "fp16":
        c.target_spec.supported_types = [tf.float16]
    if tag == "int8":
        c.representative_dataset = calibrate
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type = tf.int8
        c.inference_output_type = tf.int8
    return c.convert()


def bench(tag, data):
    it = tf.lite.Interpreter(model_content=data, num_threads=3)
    it.allocate_tensors()
    q = it.get_input_details()[0]
    o = it.get_output_details()[0]
    times = []
    matches = []
    cms = []
    for i in range(302, 339):
        x = input_array(i)
        if q["dtype"] == np.int8:
            scale, zero = q["quantization"]
            x = np.clip(np.rint(x / scale) + zero, -128, 127).astype("int8")
        it.set_tensor(q["index"], x)
        start = time.perf_counter()
        it.invoke()
        times.append(1000 * (time.perf_counter() - start))
        output = it.get_tensor(o["index"])
        assert np.isfinite(output).all()
        pred = output[0].argmax(-1)
        ref = np.array(Image.open(CACHE / (samples[i]["alias"] + "_v4.png")))
        matches.append(100 * (pred == ref).mean())
        cms.append(count(mask(i), pred))
    t = times[7:]
    m = summarize(np.stack(cms).sum(0))
    return dict(
        variant=key,
        format=tag,
        bytes=len(data),
        input_scale=q["quantization"][0],
        input_zero=q["quantization"][1],
        output_scale=o["quantization"][0],
        output_zero=o["quantization"][1],
        median_ms=np.median(t),
        p95_ms=np.percentile(t, 95),
        pixel_agreement_pct=np.mean(matches),
        **m,
    )


with open(RES / "formats_v4.csv", "w", newline="") as f:
    wr = None
    for tag in ["fp32", "fp16"]:
        data = convert(tag)
        result = bench(tag, data)
        if tag == "fp32":
            assert result["pixel_agreement_pct"] > 99.9
        (ART / (key + "_" + tag + ".tflite")).write_bytes(data)
        print("Result", result, flush=True)
        if not wr:
            wr = csv.DictWriter(f, fieldnames=list(result))
            wr.writeheader()
        wr.writerow(result)
        f.flush()
print("Exports complete")
