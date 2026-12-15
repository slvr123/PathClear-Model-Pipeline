# PathClear local dataset plan

## Current status, 15 December 2026

I have completed the first local pilot with 25 reviewed Marikina image/mask
pairs. They are training-only; their route/session structure does not support a
defensible local validation split. The mixed Cityscapes/KPV/local pilot is an
experiment, not a deployment checkpoint. Local-only follow-up runs from both
KPV and Cityscapes starting checkpoints showed Crosswalk suppression and/or
external-data regression. See the [current handoff](CURRENT_HANDOFF.md) and
[training-pipeline record](TRAINING_PIPELINE.md) for scores and caveats.

My next data step is to resolve the Crosswalk label definition and collect
varied scenes with route/session separation, including crossings and
crossing-like hard negatives. Roughly 150-200 diverse training frames is a
planning target to test, not a proven minimum or guarantee. An independent
area/route validation split should guide checkpoint choice; I keep a separate
test split untouched.

I confirmed the original sequence on 2026-09-21 after Codex proposed it during our baseline evaluation discussion.
On 2026-09-29, I first confirmed preparing the ten-class pipeline while waiting for a labeled local pilot.
The current taxonomy adds Background (ID 10) for Cityscapes sky and building facades.
Later in the same discussion, I approved a Cityscapes adaptation stage. The original run learned seven categories; the current stage also learns Background (ID 10) from Building and Sky.
I authorized a three-batch smoke test followed by one full epoch if checks pass, with classes 7-9 inactive until local training.
I will keep the epoch-19 Cityscapes baseline frozen as the reference.

1. **Check my annotation rules on a small pilot.**
   I use the eleven fixed IDs and the draft overlap rules in [the annotation guide](PATHCLEAR_ANNOTATION_GUIDE.md).
2. **Collect local footage at the intended camera position.**
   I include clear paths, narrow sidewalks, vehicles, pedestrians, barriers, discrete obstacles, vegetation, stairs, crossings, and visibly damaged pavement.
   I include intact pavement, ordinary road markings, shadows, and wet patches as contrasting examples.
3. **Split by route and session before tuning.**
   I keep neighboring frames and repeat views of the same location together, reserving independent routes for validation and final testing.
4. **Inspect the frozen baseline on development footage.**
   I compare direct resizing with aspect-ratio-preserving preprocessing before attributing errors entirely to the local setting.
   I do not inspect final-test predictions to choose preprocessing.
5. **Annotate and review a diverse pilot, then expand.**
   I completed a 25-pair pilot. I treat it as a workflow/model diagnostic, not enough evidence of local generalization. I settle class boundaries and check coverage across independent routes and classes rather than infer sufficiency from a frame count.
6. **Propose a separate, bounded fine-tuning experiment after labeled data is ready.**
   I compare the candidate with the frozen baseline on compatible classes using the same held-out local images and explicit label mapping.

## My next collection session

I will preserve complete clips and note the route, session, camera, mounting height/angle, time, and lighting.
The existing roadmap proposes 30-50 short clips across 5-8 routes and 100-200 candidate frames; these are planning estimates, not required dataset sizes or proof of sufficiency.
I will start smaller if needed to settle annotation rules, while deliberately finding examples of Stairs, Crosswalk, and Uneven Pavement.
I will include multiple instances and views, not count neighboring frames as independent evidence.
I will store clips under `datasets/pathclear_pilot/clips/`, selected images under `images/`, and ID masks under `masks/` relative to that pilot folder.
I can create those folders when I have real files to place in them.
I will add each selected image to [the empty manifest](../datasets/pathclear_pilot/manifest.json), using `mask: null` until its annotation exists.
I will follow the format and review rules in [the annotation guide](PATHCLEAR_ANNOTATION_GUIDE.md).

## What is ready now

I have preparation helpers for deterministic Cityscapes remapping, strict baseline weight transfer, and eleven-class loss/metrics.
I verified the mapping and output head with synthetic tests, then completed a three-batch GPU smoke test and one full GPU Cityscapes epoch. The first 11-output checkpoint is in `checkpoints/pathclear_11class/cityscapes_background_gpu_20261204/`; Background IoU was 83.65% on Cityscapes validation. This is not a local-scene evaluation.
I recorded the checks, file inventory, and limitations in [the preparation report](PATHCLEAR_10CLASS_PREPARATION.md).
I previously completed a seven-active-class Cityscapes experiment, with results in [the historical adaptation report](PATHCLEAR_CITYSCAPES_STAGE_2026-09-29.md). That ten-output checkpoint predates Background and remains unchanged.
I now have a saved intermediate model while local-only classes remain untrained and disabled.
The original nineteen-class training and evaluation scripts remain unchanged.

I can check the pilot manifest from WSL with:

```bash
bash run_wsl.sh scripts/validate_pathclear_pilot.py datasets/pathclear_pilot/manifest.json
```

The original generic pilot manifest remains empty; the separate CVAT-derived local pilot uses the converted masks under `C:\datasets\local-annotated\marikina-annotated\pathclear_masks\` instead.
The five previously inspected internet photographs remain qualitative examples, not a labeled local dataset or a source of local accuracy, IoU, or Dice.
After completing the smoke check and one full adaptation epoch, I requested ten additional Cityscapes epochs, continuing through epoch 11 with the same frozen-feature setup described in [the training guide](TRAINING.md).
I completed those ten epochs and retained epoch 11 as the best intermediate checkpoint; I recorded the results in [the continuation report](PATHCLEAR_EPOCHS_2_11_2026-09-29.md).
I subsequently requested and completed five additional epochs with the same settings, stopping at epoch 16 and retaining its best checkpoint.
The extra run added 0.0403 percentage points of validation mean IoU; I recorded it in [the five-epoch continuation report](PATHCLEAR_EPOCHS_12_16_2026-09-29.md).
I have not authorized feature-layer fine-tuning. I have now authorized a separate head-only pilot using the 25 reviewed CVAT image/mask pairs as training-only data. Their locations/sessions are not known well enough to split them for local validation, so checkpoint selection uses held-out Cityscapes and KPV metrics. The raw Espana frame remains held out and has no mask, so its before/after output is qualitative only; see [the current training-pipeline record](TRAINING_PIPELINE.md#local-pilot-and-held-out-espana-preview).
The first five-epoch pilot completed, but its best combined validation score (0.4403) was below the KPV starting checkpoint (0.4679), mainly because KPV Crosswalk IoU declined. I keep the KPV checkpoint as the stronger general checkpoint; the pilot result is not a deployment replacement.
