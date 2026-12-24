"""Read the recorded scores or restore this exact research archive offline."""

import argparse
import csv
import hashlib
import tempfile
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "checkpoints" / "fastscnn_manila_v4_20261220"
ZIP_SHA = "0daabaecdd387a2782363c4fb33ea365a4b13199e6b6c4e68168df949b6184df"


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            sha.update(block)
        return sha.hexdigest()


def check(directory):
    manifest = directory / "SHA256SUMS"
    if (
        digest(manifest)
        != "b17c037ae250f800078823cb932cc823d8eb5ec20b7bdd9f6ab5e0e2d90c5259"
    ):
        raise ValueError("Archive manifest differs from the recorded experiment.")
    rows = manifest.read_text(encoding="utf-8").splitlines()
    for row in rows:
        expected, name = row.split("  ", 1)
        if digest(directory / name) != expected:
            raise ValueError(f"File changed: {name}")
    print(f"Checked {len(rows)} archived files.")


def restore(path, destination=ARCHIVE):
    if digest(path) != ZIP_SHA:
        raise ValueError("Expected the original PathClear_Overnight_Experiment.zip.")
    if destination.exists():
        check(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "snapshot"
        with ZipFile(path) as z:
            z.extractall(staging)
        check(staging)
        staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--restore", type=Path, metavar="ZIP")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.restore:
        restore(args.restore)
    if args.verify:
        check(ARCHIVE)
    print("Manila v4, 39 development frames, provisional masks, seven-class mIoU")
    with (HERE / "comparison.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "test":
                print(f"{row['model']:18} {float(row['miou7_pct']):6.2f}%")


if __name__ == "__main__":
    main()
