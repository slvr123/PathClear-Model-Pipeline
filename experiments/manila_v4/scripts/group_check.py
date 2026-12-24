"""Check spatial concentration of errors without refitting models."""

import csv
from pathlib import Path

import numpy as np

root = Path.cwd() / "results"
rows = [a for a in csv.DictReader((root / "split.csv").open()) if a["split"] != "train"]
assert len(rows) == 76 and len({a["alias"] for a in rows}) == 76
with (root / "groups.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(
        [
            "variant",
            "split",
            "site",
            "group",
            "n",
            "road_pixels",
            "road_as_sidewalk_pct",
            "sidewalk_pixels",
            "sidewalk_as_road_pct",
            "sidewalk_recall_pct",
        ]
    )
    for variant in ["V1", "V2", "V3", "V4", "V5"]:
        c = np.load(root / (variant + "_counts.npy"))
        for split, site, group in sorted(
            {(a["split"], a["site"], a["group"]) for a in rows}
        ):
            ix = [
                i
                for i, a in enumerate(rows)
                if (a["split"], a["site"], a["group"]) == (split, site, group)
            ]
            m = c[ix].sum(0)
            road, side = m[0].sum(), m[1].sum()

            def pct(count, n):
                return round(100 * count / n, 3) if n else ""

            w.writerow(
                [
                    variant,
                    split,
                    site,
                    group,
                    len(ix),
                    road,
                    pct(m[0, 1], road),
                    side,
                    pct(m[1, 0], side),
                    pct(m[1, 1], side),
                ]
            )
