# My training pipelines

Current handoff summary and recommended next actions: [CURRENT_HANDOFF.md](CURRENT_HANDOFF.md).

## Fast-SCNN segmentation

```text
Cityscapes -> dataset loader -> 19-class Fast-SCNN baseline
-> PathClear class remapping + custom Philippine dataset
-> fine-tuning -> held-out evaluation -> TFLite deployment
```

I retain the existing Fast-SCNN code and the frozen baseline checkpoint.
`dataset_config.py` selects the external data root; `dataset_loader.py` pairs RGB images with trainId masks.
It resizes RGB with bilinear interpolation, masks with nearest-neighbor interpolation, and normalizes RGB to 0..1.
Void pixels receive zero sample weights.
`fast_scnn.py` produces per-pixel logits at 512 x 1024.

I use `pathclear_taxonomy.py` as the executable source of truth for the eleven classes and Cityscapes mapping.
`configs/pathclear_classes.yaml` records those same zero-based IDs for the handoff; it is not loaded by the training scripts.
Cityscapes supports Road, Sidewalk, Person, Vehicle, Boundary, Obstacle, Vegetation, and Background (ID 10).
Building and Sky map to Background; Wall and Fence map to Boundary. Stairs, Crosswalk, and Uneven pavement require reviewed local annotations.
The earlier saved ten-output checkpoints predate Background. The current trainer creates an eleven-output head and trains IDs 0-6 plus Background (10), leaving IDs 7-9 inactive until local supervision is available.
On 2026-12-04, one full head-only epoch completed on the WSL GTX 1050 Ti: 2,975 training images, 500 validation images, batch size 1, at 512 x 1024. The feature layers stayed frozen; the fresh 11-output classifier was trained from the original 19-class baseline. Validation mIoU over the eight active classes was 63.13%, pixel accuracy 90.65%; Background IoU was 83.65%. This is an initial Cityscapes adaptation result, not a local-data or KPV evaluation.
The checkpoint and detailed metrics are in [`checkpoints/pathclear_11class/cityscapes_background_gpu_20261204/`](../checkpoints/pathclear_11class/cityscapes_background_gpu_20261204/). The original baseline checkpoint is unchanged. KPV checkpoint scores from ten-output models are historical; new KPV runs must start from the eleven-output model and select on Cityscapes mIoU over IDs 0-6 and 10 plus full-frame KPV Crosswalk IoU.
The Cityscapes trainer supports repeated full-data epochs and selects `best.keras` using validation mIoU; the default full run is 20 epochs. It records both the best epoch's metrics and the final epoch's metrics, plus shared-class mIoU excluding Background and Background IoU in `result.json`. The historical no-Background run peaked at 68.5992% seven-class validation mIoU at epoch 16. That is a reference, not a strict ablation: its Building pixels were merged into Boundary and its Sky pixels were ignored, whereas this run maps both to Background. The epoch-16 checkpoint is not present in the current workspace/WSL run directory, so only its documented score is available. Compare shared-class results with the label-map difference in mind; Background IoU is reported separately.

The 20-epoch 11-class run completed on the WSL GTX 1050 Ti. Its best checkpoint was epoch 20: eight-active-class validation mIoU 64.3191%, pixel accuracy 90.9208%, seven shared classes' mIoU excluding Background 61.5195%, and Background IoU 83.9167%. It completed all 59,500 optimizer updates; the frozen-feature, reserved-output, checkpoint reload, and baseline-integrity checks passed. The checkpoint, per-class results, history, and run record are in [`checkpoints/pathclear_11class/cityscapes_background_gpu_20ep_20261204/`](../checkpoints/pathclear_11class/cityscapes_background_gpu_20ep_20261204/).

## Current 11-class KPV continuation preparation

The KPV dataset is available at `C:\datasets\crosswalks`: 300 paired real frames and 3,000 paired synthetic frames. The original `crosswalk_split.json` was not present in the accessible Windows dataset or workspace, so a replacement manifest was generated at `C:\datasets\crosswalks\crosswalk_split.json` with 58 real validation frames held out by source-video group, 242 real training frames, and all synthetic frames in training. The seed and per-weather target counts are recorded in the manifest. This is a new validation split and its metrics must not be presented as an exact reproduction of the historical KPV run.

The replacement split generator is [`scripts/create_kpv_split_manifest.py`](../scripts/create_kpv_split_manifest.py). The manifest loader accepts equivalent Windows and WSL-mounted drive roots. KPV GPU smoke testing passed using the current 11-output Cityscapes checkpoint.

The 10-epoch KPV fine-tune completed on the WSL GTX 1050 Ti from the 20-epoch Background checkpoint. It used 8,000 total mixed-stream steps, head-only training, and selected `best.keras` by the combined Cityscapes-supported mIoU/KPV full-frame Crosswalk IoU score with the flood penalty. Teacher labels generated from the Cityscapes checkpoint covered all 3,300 KPV frames at confidence threshold 0.7 (mean confident pixel fraction 69.3%), avoiding the older horizon split for unmarked scenery. Best was epoch 6 (history row 5): KPV full-frame Crosswalk IoU 36.93%, precision 42.51%, recall 73.77%, Cityscapes supported-class mIoU 63.86%, and combined score 0.4679. Final epoch 10 scored KPV IoU 36.76% and Cityscapes supported-class mIoU 64.09%. No flood penalty applied. The checkpoint reloads as an ungated 11-output model. Because the replacement validation split was reconstructed by source-video groups, these values are not an exact reproduction of historical KPV results. Checkpoint, history, and run record are in [`checkpoints/pathclear_11class/cityscapes_kpv_teacher_gpu_10ep_20261212/`](../checkpoints/pathclear_11class/cityscapes_kpv_teacher_gpu_10ep_20261212/).

## Local pilot and held-out Espana preview

The current KPV checkpoint was run on `dataset_espanya_000044.jpg` before local tuning. This 800x400 raw frame is kept out of training and has no ground-truth mask, so its prediction is qualitative only. The baseline predicted 66.50% of its pixels as Crosswalk, a visible domain-mismatch error rather than an accuracy result. Stairs (ID 7) and Uneven Pavement (ID 9) were suppressed in this baseline preview because they have no training labels in that checkpoint.

The preview helper is [`scripts/preview_pathclear_image.py`](../scripts/preview_pathclear_image.py); it saves a color prediction, overlay, class-area report, and checkpoint-integrity check. The local trainer is [`scripts/train_pathclear_local.py`](../scripts/train_pathclear_local.py). It requires exactly 25 matched local image/mask pairs, rejects invalid IDs and mismatched dimensions, and excludes the six unannotated images. All 25 annotated frames are training-only because their route/session identities do not permit a defensible local split. The held-out Espana image is explicitly checked and never loaded into the training dataset.

The pilot starts from the KPV checkpoint without modifying it, keeps feature layers frozen, and samples 50% local, 25% Cityscapes, and 25% KPV batches for five 400-step epochs at learning rate 0.0001. Checkpoint selection uses the existing held-out Cityscapes-supported mIoU/KPV full-frame Crosswalk score; it does not use a local training score. Stairs has a small amount of local supervision; Uneven Pavement has no pixels in these masks and remains untrained. No local accuracy or IoU can be reported from the unlabeled Espana frame.

The pilot completed all 2,000 updates. Its best within-run checkpoint was epoch 1: Cityscapes supported-class mIoU 64.21%, KPV full-frame Crosswalk IoU 33.50%, and combined score 0.4403. Compared with the KPV starting checkpoint (63.86%, 36.93%, 0.4679), Cityscapes improved slightly but KPV IoU fell 3.42 percentage points and the combined score fell. The local checkpoint is therefore an experiment, not a replacement for the KPV checkpoint. On the held-out Espana frame, using the same active classes in both previews, predicted Crosswalk coverage decreased from 66.50% to 53.05% and Road increased from 6.39% to 15.93%; this is a qualitative change only, and the large Crosswalk region remains visibly wrong. Before/after panels are in [`visuals/espana_local_pilot_before_20261212/`](../visuals/espana_local_pilot_before_20261212/) and [`visuals/espana_local_pilot_after_shared_20261212/`](../visuals/espana_local_pilot_after_shared_20261212/). The pilot checkpoint and validation history are in [`checkpoints/pathclear_11class/local_pilot_gpu_5ep_20261212/`](../checkpoints/pathclear_11class/local_pilot_gpu_5ep_20261212/).

The [local training preview](../visuals/marikina_local_pilot_train_preview_20261212/contact_sheet.png) shows all 25 training frames as photo, CVAT mask, and pure pilot prediction (no blended overlay). These are in-sample visualizations, not an independent evaluation; the noisy predictions are visible even on training frames. The contact sheet can be regenerated with `CUDA_VISIBLE_DEVICES=0 bash ./run_wsl.sh scripts/preview_pathclear_local_dataset.py --output-dir visuals/marikina_local_pilot_train_preview_20261212`.

The unannotated `marikina_000016.jpg` was also checked: it is present in the source image directory, has no matching mask, and is absent from the trainer's recorded 25 pairs. This is a more relevant same-domain visual check than Espana, but it has no ground truth and may be close in route/session to training frames, so it is not an independent local score. On this 800x400 image, predicted Crosswalk coverage decreased from 33.00% with the KPV checkpoint to 25.24% with the local pilot checkpoint; substantial Crosswalk prediction remains. Matched before/after previews are in [`visuals/marikina_000016_before_local_20261212/`](../visuals/marikina_000016_before_local_20261212/) and [`visuals/marikina_000016_after_local_20261212/`](../visuals/marikina_000016_after_local_20261212/).

CVAT annotations for `marikina_000030.jpg` were provided later and converted to a mask for a single-frame diagnostic. The user confirmed the annotation is accurate; an earlier visual guess that the foreground was a vehicle was wrong. With IDs 7 and 9 suppressed in both previews, the KPV prediction scored Crosswalk IoU 17.08% (precision 17.89%, recall 79.06%); the local pilot scored 14.00% (precision 16.34%, recall 49.48%). Predicted Crosswalk coverage fell from 57.03% to 39.09%, versus 12.91% of pixels marked Crosswalk in this mask. All-class mIoU was very low on this frame (KPV 7.18%, local pilot 10.16%; the ground-truth-supported-class averages were 8.08% and 11.43%). Uneven Pavement accounts for 7.23% of the mask but was suppressed in both previews. The user notes this frame is almost identical to `marikina_000029.jpg`, which was in the pilot training set; therefore, this is a near-duplicate fit check, not an independent validation estimate. The colored mask/prediction comparison and metrics are in [`visuals/marikina_000030_annotation_validation_20261214/evaluation_with_preview_constraints/`](../visuals/marikina_000030_annotation_validation_20261214/evaluation_with_preview_constraints/); the evaluator is [`scripts/evaluate_pathclear_predictions.py`](../scripts/evaluate_pathclear_predictions.py).

To test local-only updates, a second five-epoch run started from the KPV checkpoint and trained on the 25 local pairs only; it was not initialized from random weights. Feature layers remained frozen, and Cityscapes/KPV were retained as validation sets and used to select `best.keras`. As local-only training progressed, external retention deteriorated: Cityscapes supported-class mIoU/KPV Crosswalk IoU fell from 63.96%/20.75% at epoch 1 to 53.54%/2.53% at epoch 5. On the annotated near-duplicate frame 030, Crosswalk IoU was 7.34% for `best.keras` (epoch 1) and 0% for `last.keras` (epoch 5), versus 17.08% for the KPV checkpoint and 14.00% for the mixed pilot; predicted Crosswalk coverage was 20.17% and 1.62%, respectively, versus 12.91% in the annotation. The epoch-5 model therefore suppresses Crosswalk too far on this frame, while the epoch-1 version also loses much of the KPV Crosswalk response. It improved frame-030 pixel accuracy over the KPV and mixed checkpoints (22.59% at epoch 1; 26.70% at epoch 5), but the all-class mIoU results were mixed (ground-truth-supported classes: 12.64% and 12.09%; all classes with nonzero union: 11.24% and 9.67%). These results are diagnostic only because frame 030 is almost identical to training frame 029, and IDs 7 and 9 were suppressed in all predictions. The run confirms that excluding external training batches quickly forgets external behavior; it does not isolate the effect of removing pretrained initialization. Checkpoints and history are in [`checkpoints/pathclear_11class/local_only_from_kpv_gpu_5ep_20261214/`](../checkpoints/pathclear_11class/local_only_from_kpv_gpu_5ep_20261214/), and the four-model comparison is [`visuals/marikina_000030_annotation_validation_20261214/evaluation_local_only_20261214/evaluation_comparison.png`](../visuals/marikina_000030_annotation_validation_20261214/evaluation_local_only_20261214/evaluation_comparison.png).

The follow-up local-only run started from the Cityscapes-only 11-class checkpoint and used the same 25 local pairs, five epochs, and 400 steps per epoch. GPU visibility was restored by setting `CUDA_VISIBLE_DEVICES=0` inside WSL before invoking `run_wsl.sh`; setting the variable in PowerShell did not reach the WSL process, and the runner's default hid the GPU. The GTX 1050 Ti was detected by TensorFlow, cuDNN loaded, and the run completed. Cityscapes supported-class mIoU declined from 64.38% at epoch 1 to 56.64% at epoch 5. KPV Crosswalk IoU and the combined checkpoint-selection score were 0 for all five epochs, so `best.keras` is merely the first-epoch tie, not a meaningful external-validation winner. On frame 030, Crosswalk IoU and predicted Crosswalk area were both 0% for epoch 1 and epoch 5 (ground truth: 12.91%); supported-class mIoU was 13.49% and 11.84%, respectively. This local-only run did not recover Crosswalk from the Cityscapes initialization. Frame 030 is still a near-duplicate of training frame 029, and IDs 7 and 9 were suppressed, so these single-frame scores are diagnostic only. The run record and history are in [`checkpoints/pathclear_11class/local_only_from_cityscapes_gpu_5ep_20261215/`](../checkpoints/pathclear_11class/local_only_from_cityscapes_gpu_5ep_20261215/); the six-model annotation comparison is [`visuals/marikina_000030_annotation_validation_20261214/evaluation_cityscapes_local_20261215/evaluation_comparison.png`](../visuals/marikina_000030_annotation_validation_20261214/evaluation_cityscapes_local_20261215/evaluation_comparison.png).

The baseline preview can be reproduced with:

```bash
CUDA_VISIBLE_DEVICES=0 bash ./run_wsl.sh scripts/preview_pathclear_image.py \
  --image /mnt/c/datasets/local/Espana_Split/Validation/dataset_espanya_000044.jpg \
  --checkpoint checkpoints/pathclear_11class/cityscapes_kpv_teacher_gpu_10ep_20261212/best.keras \
  --output-dir visuals/espana_local_pilot_before_20261212
```

The matched-class post-training preview can be reproduced with:

```bash
CUDA_VISIBLE_DEVICES=0 bash ./run_wsl.sh scripts/preview_pathclear_image.py \
  --image /mnt/c/datasets/local/Espana_Split/Validation/dataset_espanya_000044.jpg \
  --checkpoint checkpoints/pathclear_11class/local_pilot_gpu_5ep_20261212/best.keras \
  --output-dir visuals/espana_local_pilot_after_shared_20261212 \
  --disable-class-ids 7,9
```

The pilot training command is:

```bash
CUDA_VISIBLE_DEVICES=0 bash ./run_wsl.sh scripts/train_pathclear_local.py \
  --mode full --epochs 5 --steps-per-epoch 400 \
  --output-dir checkpoints/pathclear_11class/local_pilot_gpu_5ep_20261212
```

```bash
CUDA_VISIBLE_DEVICES=0 bash ./run_wsl.sh -u scripts/train_pathclear_cityscapes.py \
  --mode full --epochs 20 \
  --output-dir checkpoints/pathclear_11class/cityscapes_background_gpu_20ep_20261204
```
The existing Cityscapes adaptation experiment is documented in [TRAINING.md](TRAINING.md) and [the stage report](PATHCLEAR_CITYSCAPES_STAGE_2026-09-29.md).
I distinguish that experiment from Philippine fine-tuning and local accuracy.

I use `train.py` for the original baseline and the existing PathClear training/continuation scripts for their documented stages.
I evaluate on held-out data and preserve route/session separation before considering deployment.
`scripts/export_pathclear_tflite.py` and `scripts/verify_pathclear_tflite_bundle.py` provide the existing export and verification path.
I follow their command help and [TRAINING.md](TRAINING.md), including deployment-bundle checks, rather than treating a successful conversion as device readiness.

My first infrastructure check from the project directory in WSL is:

```bash
bash run_wsl.sh tests/test_pipeline.py
```

This reads one batch and runs inference with random model weights; it does not evaluate a trained checkpoint or train.
I keep checkpoints, generated bundles, and evaluation outputs local.
That first infrastructure check is separate from the training experiments recorded above.

## Experimental TinyML/FOMO

```text
PathClear images / reviewed converted annotations
-> resize/preprocess -> FOMO-compatible object labels
-> TinyML/FOMO training -> quantization
-> deployment experiment on ESP32 / ESP32-S3 candidate
```

I isolate this work in `tinyml/` and plan to use the `tinyml-fomo` branch after the initial repository push.
FOMO remains experimental and does not replace Fast-SCNN.
I first agree object definitions, annotation format, input geometry, target board, and an independent test split.
I transform annotations with the same resize/crop geometry as images and check whether small or adjacent objects remain distinguishable.
I then measure quantized accuracy, memory use, camera integration, and latency on the actual board.
ESP32 and ESP32-S3 are candidates, not verified deployment targets for this project.
The FOMO pipeline lives on the `tinyml-fomo` branch, starting from [tinyml/fomo/README.md](https://github.com/slvr123/PathClear-Model-Pipeline/blob/tinyml-fomo/tinyml/fomo/README.md).
I start with [tinyml/README.md](../tinyml/README.md) before selecting tooling or collecting annotations.
