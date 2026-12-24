from pathlib import Path

import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="PathClear")
class ActiveClasses(keras.layers.Layer):
    def __init__(self, active_ids, **kwargs):
        super().__init__(**kwargs)
        self.active_ids = tuple(active_ids)

    def call(self, logits):
        return tf.where(
            tf.constant([i in self.active_ids for i in range(10)]),
            tf.cast(logits, tf.float32),
            -1e9,
        )

    def get_config(self):
        return {**super().get_config(), "active_ids": list(self.active_ids)}


models = {
    "original": (
        "original/epoch19.keras",
        "47a248f9c3ee5f38194eb7071c035b4bc1c3c01254bec8bb44bbc240409321d7",
    ),
    "adapted": (
        "original/epoch16.keras",
        "0789ec26e12f801b79eaf59c47e3e9b0fa638e8ef5d205e0ee006973fa585b95",
    ),
    "public": (
        "openmmlab_test/fastscnn19.keras",
        "eb314287bc5227bc28db757f60740d3be733d5328bc14c2b9130f319d23a77c3",
    ),
}
root = Path("out")
(root / "predictions").mkdir(exist_ok=True, parents=True)
