"""Experimental port of the pinned OpenMMLab Fast-SCNN to Keras and float32 TFLite.
Run from a new folder with pathclear_eval.py. Supply an RGB test image as the
first argument. The second optional argument is the downloaded .pth file.
Uses the PathClear loader convention of RGB floats scaled to [0,1].
The output is 19 logits per pixel. Apply argmax before the PathClear mapping.
"""

import math
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers as L

from pathclear_eval import F, get_weights, logits, normalize, torch


def build(w):
    def block(x, p, stride=1, dw=False, act=True):
        kernel = w[p + ".conv.weight"].numpy()
        name = p.replace(".", "_")
        k = kernel.shape[-1]
        if stride == 2:
            x = L.ZeroPadding2D(1)(x)
        args = {
            "kernel_size": k,
            "strides": stride,
            "padding": "valid" if stride == 2 else "same",
            "use_bias": False,
            "name": name,
        }
        layer = L.DepthwiseConv2D(**args) if dw else L.Conv2D(kernel.shape[0], **args)
        x = layer(x)
        layer.set_weights(
            [kernel.transpose(2, 3, 0, 1) if dw else kernel.transpose(2, 3, 1, 0)]
        )
        bn = L.BatchNormalization(epsilon=1e-5, momentum=0.99, name=name + "_bn")
        x = bn(x)
        bn.set_weights(
            [
                w[p + ".bn." + key].numpy()
                for key in ("weight", "bias", "running_mean", "running_var")
            ]
        )
        return L.ReLU()(x) if act else x

    inp = L.Input((512, 1024, 3), name="rgb_zero_to_one")
    x = L.Normalization(
        mean=[0.485, 0.456, 0.406],
        variance=np.square([0.229, 0.224, 0.225]).tolist(),
        name="normalize_rgb",
    )(inp)
    p = "backbone.learning_to_downsample."
    x = block(x, p + "conv", 2)
    for i in (1, 2):
        x = block(x, p + f"dsconv{i}.depthwise_conv", 2, True, False)
        x = block(x, p + f"dsconv{i}.pointwise_conv")
    hi = x
    p = "backbone.global_feature_extractor."
    for i, s in enumerate([2, 2, 1], 1):
        for j in range(3):
            y = x
            q = p + f"bottleneck{i}.{j}.conv."
            x = block(x, q + "0")
            x = block(x, q + "1", s if j == 0 else 1, True)
            x = block(x, q + "2", act=False)
            if y.shape == x.shape:
                x = L.Add()([x, y])
    h, b = int(x.shape[1]), int(x.shape[2])
    # PyTorch adaptive average pooling has overlapping windows for nondivisors.
    # Use fixed slices and means so the portable graph requires no custom ops.
    parts = [x]
    for j, n in enumerate((1, 2, 3, 6)):
        rows = []
        for r in range(n):
            row = []
            for c in range(n):
                patch = x[
                    :,
                    r * h // n : math.ceil((r + 1) * h / n),
                    c * b // n : math.ceil((c + 1) * b / n),
                    :,
                ]
                row.append(L.GlobalAveragePooling2D(keepdims=True)(patch))
            rows.append(L.Concatenate(axis=2)(row) if n > 1 else row[0])
        pooled = L.Concatenate(axis=1)(rows) if n > 1 else rows[0]
        parts.append(L.Resizing(h, b)(block(pooled, p + f"ppm.{j}.1")))
    x = block(L.Concatenate()(parts), p + "out")
    p = "backbone.feature_fusion."
    x = block(L.Resizing(64, 128)(x), p + "dwconv", dw=True)
    x = L.ReLU()(
        L.Add()(
            [
                block(x, p + "conv_lower_res", act=False),
                block(hi, p + "conv_higher_res", act=False),
            ]
        )
    )
    for j in (0, 1):
        x = block(x, f"decode_head.convs.{j}.depthwise_conv", dw=True, act=False)
        x = block(x, f"decode_head.convs.{j}.pointwise_conv")
    x = L.Dropout(0.1, name="features_before_classifier")(x)
    head = L.Conv2D(
        int(w["decode_head.conv_seg.bias"].numel()), 1, name="classifier_logits"
    )
    x = head(x)
    head.set_weights(
        [
            w["decode_head.conv_seg.weight"].numpy().transpose(2, 3, 1, 0),
            w["decode_head.conv_seg.bias"].numpy(),
        ]
    )
    return keras.Model(
        inp,
        L.Resizing(512, 1024, name="full_resolution_logits")(x),
        name="openmmlab_fastscnn",
    )


def check(ref, out, tag):
    agrees = np.mean(ref.argmax(-1) == out.argmax(-1))
    error = np.abs(ref - out)
    print(
        tag,
        "agreement %",
        agrees * 100,
        "max abs",
        error.max(),
        "mean abs",
        error.mean(),
        flush=True,
    )
    if agrees < 0.9999 or error.mean() > 0.001 or not np.isfinite(out).all():
        raise RuntimeError("Parity test failed")


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Pass a test image and optionally a checkpoint path.")
    torch.set_num_threads(3)
    dst = Path("openmmlab_test")
    dst.mkdir(exist_ok=False)
    w = get_weights(Path(sys.argv[2]) if len(sys.argv) > 2 else None, "cpu")
    model = build(w)
    model.save(dst / "fastscnn19.keras")
    model = keras.models.load_model(dst / "fastscnn19.keras", compile=False)
    print("Keras reload OK", model.count_params(), flush=True)
    x = torch.tensor(
        np.array(Image.open(sys.argv[1]).convert("RGB")), dtype=torch.float32
    ).permute(2, 0, 1)[None]
    x = F.interpolate(x, size=(512, 1024), mode="bilinear", align_corners=False)
    inp = x.permute(0, 2, 3, 1).contiguous().numpy() / 255.0
    ref = logits(normalize(x), w).permute(0, 2, 3, 1).numpy()
    check(ref, model(inp, training=False).numpy(), "Keras")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    buf = converter.convert()
    interpreter = tf.lite.Interpreter(model_content=buf, num_threads=3)
    interpreter.allocate_tensors()
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], inp)
    interpreter.invoke()
    check(
        ref,
        interpreter.get_tensor(interpreter.get_output_details()[0]["index"]),
        "Lite",
    )
    (dst / "fastscnn19.tflite").write_bytes(buf)
    print("TFLite size", len(buf))


if __name__ == "__main__":
    main()
