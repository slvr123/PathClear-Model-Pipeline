# PathClear current handoff

Status: 15 December 2026. This is the current starting point for the PathClear
Fast-SCNN training work. Older dated handoffs are historical records; use this
page and [the experiment log](TRAINING_PIPELINE.md) for current model status.

## Current pipeline

- The active PathClear model has 11 output classes at 512 x 1024. Its class IDs
  and Cityscapes remapping are defined in `pathclear_taxonomy.py`.
- The current Cityscapes-only checkpoint is
  `checkpoints/pathclear_11class/cityscapes_background_gpu_20ep_20261204/best.keras`.
  It was selected after 20 head-only epochs and reached 64.32% mIoU on the
  eight Cityscapes-supported classes.
- The current KPV continuation starts from that checkpoint and adds KPV
  Crosswalk supervision. Its best checkpoint is
  `checkpoints/pathclear_11class/cityscapes_kpv_teacher_gpu_10ep_20261212/best.keras`:
  KPV full-frame Crosswalk IoU 36.93%, Cityscapes supported-class mIoU 63.86%.
  Its 58-frame real KPV validation split was reconstructed by source-video
  groups; this is not an exact reproduction of earlier KPV scores.
- Local adaptation currently uses 25 reviewed Marikina image/mask pairs. They
  are training-only: there is no independent local validation split from this
  route/session collection. Frame 030 is nearly identical to training frame
  029, so its score is a diagnostic fit check, not generalization evidence.

## Local pilot findings

The five-epoch mixed pilot started from the KPV checkpoint, kept feature layers
frozen, and sampled local, Cityscapes, and KPV batches. Its best external
validation checkpoint was epoch 1, with a combined score of 0.4403, Cityscapes
supported-class mIoU 64.21%, and KPV Crosswalk IoU 33.50%. On annotated frame
030, it scored 14.00% Crosswalk IoU and predicted 39.09% of pixels as
Crosswalk; the annotation marks 12.91%.

Two later local-only runs used the same local pairs and frozen features:

- Starting from KPV, local-only training quickly reduced Crosswalk response
  and degraded external KPV/Cityscapes retention.
- Starting from Cityscapes, Crosswalk IoU was zero on the held-out KPV
  validation stream throughout training. Its external combined score was
  therefore zero for every epoch, so `best.keras` is only the first-epoch tie.
  Frame 030 also received zero Crosswalk prediction at epochs 1 and 5.

Neither local-only result is a recommended production checkpoint. These
experiments show that local-only head updates can suppress Crosswalk but do not
establish that a useful local model has been learned. Full metrics and
limitations are in [TRAINING_PIPELINE.md](TRAINING_PIPELINE.md).

## Important open issue: Crosswalk annotation contract

The [annotation guide](PATHCLEAR_ANNOTATION_GUIDE.md) currently defines
Crosswalk as visible crossing paint, while KPV supervision and the user's
confirmed frame-030 annotation treat a crossing as a filled polygon/zone. These
are different targets. Confirm one consistent definition and review existing
masks against it before expanding annotations or comparing class scores across
sources.

The segmentation display palette is aligned to the current CVAT label colors;
these colors are visual only and do not determine the class IDs.

## Recommended next work

1. Reconcile and document the Crosswalk target definition; audit the existing
   local masks and relevant KPV annotations for consistency.
2. Expand the local collection with varied scenes and hard negatives, grouped
   by route/session so neighboring frames do not inflate the apparent sample
   count. A planning target of roughly 150-200 diverse training frames is a
   hypothesis, not a validated sufficiency threshold.
3. Use an independent route/area validation split to choose local checkpoints.
   Keep a separate test split untouched until the model and settings are fixed.
4. Report per-class IoU, Crosswalk precision/recall, false-positive coverage,
   and supported-class mIoU. Do not select solely on visual smoothness or
   aggregate pixel accuracy.
5. Treat all existing local previews as diagnostics. No checkpoint is approved
   for deployment, and the broader live mobility system is not validated.

## Running with the current WSL GPU setup

The WSL environment is under `/home/nacsi/venvs/pathclear`. The runner hides
GPUs by default. In WSL, set visibility on the same command:

```bash
cd /mnt/c/Users/ALLAN/dev/PathClear-Model-Pipeline
CUDA_VISIBLE_DEVICES=0 ./run_wsl.sh -c \
  "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

The GTX 1050 Ti was detected by TensorFlow 2.21, cuDNN loaded, and the
head-only local training smoke test and five-epoch run completed. See
[WSL_GPU.md](WSL_GPU.md) for the runner's default and the verified command.

## Where to start

- [Training pipeline and experiment results](TRAINING_PIPELINE.md)
- [Local collection plan](LOCAL_DATASET_PLAN.md)
- [Annotation rules](PATHCLEAR_ANNOTATION_GUIDE.md)
- [Dataset setup](DATASET_SETUP.md)
- [WSL GPU setup](WSL_GPU.md)

Datasets, checkpoints, and generated previews are local artifacts and are not
included in Git. Preserve existing local outputs; do not overwrite completed
experiment directories.
