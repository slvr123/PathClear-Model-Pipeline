# Fast-SCNN on Manila v4, 20 December 2026

Use the OpenMMLab Cityscapes checkpoint as the new starting point. Keep the
original self-trained 19-class epoch 19 model and the epoch 16 Cityscapes
adaptation as controls. Neither control learned from Manila. Remapping class
IDs changes scoring without training any weights.

[Full experiment record](../../docs/FAST_SCNN_EXPERIMENTS.md) · [Next collection](../../docs/LOCAL_1K_PLAN.md)

## What changed

All rows in [the results](comparison.csv) use the same seven shared classes
and 1024 × 512 resolution. Rows marked `test` refer to 39 development frames.
There were 302 training and 37 validation images. Binondo and España each
appear in every split. All 378 reference masks are provisional.

| Comparison | Seven-class mIoU | Interpretation |
| --- | ---: | --- |
| Original vs V1 | 17.28% vs 41.11% | Two Cityscapes checkpoints before Manila training |
| Adapted vs V1 | 18.06% vs 41.11% | Additional Cityscapes-only control |
| Adapted + Manila vs V2 | 31.42% vs 48.35% | Both fitted a local classifier on frozen features |
| V3 | 53.98% | Tune fusion, decoder and classifier |
| V4 | 56.53% | Also tune the final global feature layer |
| V5 | 54.47% | V4 layer set, road penalty and higher class weight cap |

V3 through V5 each start from the same V2 epoch 4 head. V4 mislabels 16.24%
of road pixels as sidewalk. V5 lowers this to 7.22% while sidewalk recall falls
from 66.93% to 45.81%. Both scored zero IoU on stairs, crossings and uneven
pavement. Keep both for offline evaluation. Review labels, reserve an unseen
route and measure Android performance before any deployment decision.

The public [OpenMMLab model](https://github.com/open-mmlab/mmsegmentation/tree/main/configs/fastscnn)
has 19 outputs. V2 through V5 have 11 outputs including background at ID 10.
Ignore label 255. The existing app expects ten classes. Preserve its contract.
The 500-image Cityscapes evaluation of the public checkpoint remains pending.

## Inspect or restore from the repository root

Only Python's standard library is needed for these commands.

```sh
python experiments/manila_v4/archive.py
python experiments/manila_v4/archive.py --restore /path/to/PathClear_Overnight_Experiment.zip
python experiments/manila_v4/archive.py --verify
```

The immutable snapshot lives under checkpoints/fastscnn_manila_v4_20261220.
The restore command checks the archive and every file. The original ZIP includes
the V1 weights, V2 head, V3–V5 parameter subsets, V4/V5 Keras and TFLite files,
the Cityscapes validator and per-frame metrics. Keep this folder private.
The original dataset and team controls are separate.

## Reproduce this historical experiment

The scripts pin the original splits and input hashes. Use reviewed data and
the normal pipeline for future training. To reproduce the archived work only,
use a new ignored run directory in Linux or WSL. The recorded environment used
Python 3.12, PyTorch 2.8.0 CPU, TensorFlow CPU 2.20.0, Keras 3.16.0,
NumPy 2.2.6 and Pillow 13.0.0. Keep assertions enabled.

```bash
set -eu
repo="$PWD"
exp="$repo/experiments/manila_v4"
snapshot="$repo/checkpoints/fastscnn_manila_v4_20261220"
mkdir -p "$repo/runs"
cd "$(mktemp -d "$repo/runs/manila-v4.XXXXXX")"
mkdir original artifacts results
cp /path/to/PathClear-Manila-v4.zip original/manila.zip
cp "$snapshot/artifacts/fast.pth" fast.pth
cp "$snapshot/artifacts/starting_head.npz" artifacts/
cp "$snapshot/results/split.csv" results/
python "$exp/scripts/verify_data.py"
python "$exp/scripts/follow.py"
python "$exp/scripts/train.py"
python "$exp/scripts/measure.py"
python "$exp/scripts/group_check.py"
python "$exp/scripts/deploy.py"
python "$exp/scripts/export_alternative.py"
```

The first export uses the validation-selected candidate, originally V5. The
second exports V4. Optional cross_site.py and threshold.py are diagnostics.
For a separate rerun of the local classifier comparison, use the same working
directory setup through verify_data.py. Copy the team controls to
original/epoch19.keras and original/epoch16.keras. Then run the following.

```bash
mkdir -p openmmlab_test
cp "$snapshot/cityscapes/fastscnn19.keras" openmmlab_test/
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
python "$exp/comparison/features.py"
python "$exp/comparison/fit_heads.py"
python "$exp/comparison/evaluate.py"
```

The comparison writes out/manila_results.csv and out/public_tuned.npz.
The latter is the V2 head. The archived copy is artifacts/starting_head.npz.
The comparison and later experiments use Keras and PyTorch respectively.
Small numerical differences are expected.
