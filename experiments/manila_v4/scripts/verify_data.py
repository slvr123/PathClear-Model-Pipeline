"""Check the private Manila v4 archive before reproducing the historical run."""

import collections
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

if not __debug__:
    raise RuntimeError("Enable assertions for data verification.")
path = Path("original/manila.zip")
if (
    hashlib.sha256(path.read_bytes()).hexdigest()
    != "0127e31b546bf0bf74e5e23589864746c14abf27376888e5220acf3cd9fa245d"
):
    raise ValueError("Expected the original Manila v4 archive.")
z = zipfile.ZipFile(path)
assert (
    hashlib.sha256(z.read("manifest.json")).hexdigest()
    == json.loads(z.read("verification.json"))["manifest_sha256"]
)
s = json.loads(z.read("manifest.json"))["samples"]
groups = {}
hashes = {}
counts = {}
for a in s:
    split = a["split"]
    for k in ["image", "mask"]:
        b = z.read(a[k])
        assert hashlib.sha256(b).hexdigest() == a[k + "_sha256"]
        p = Image.open(io.BytesIO(b))
        assert p.size == (800, 400)
        if k == "mask":
            x = np.array(p)
            assert x.ndim == 2 and ((x < 11) | (x == 255)).all()
            if split != "test":
                counts[split] = counts.get(split, 0) + np.bincount(
                    x.flatten(), minlength=256
                )
    assert groups.setdefault(a["scene_group"], split) == split
    assert hashes.setdefault(a["image_sha256"], split) == split
print(
    "unique",
    len(hashes),
    "groups",
    collections.Counter(groups.values()),
    "reviewed",
    collections.Counter(a["reviewed"] for a in s),
)
for k, v in counts.items():
    print(k, v[:11], v[255])
