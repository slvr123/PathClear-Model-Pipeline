# First 1,000 local images

**Collection in progress · 20 December 2026**

The team reports roughly 350 images toward an initial goal of 1,000, leaving about 650 before quality checks. Members are collecting individually. The [Manila v4 experiment](FAST_SCNN_EXPERIMENTS.md) used 378 archived frames. Check overlap by source, route, time and image similarity before combining counts. Add the other local datasets after the first collection round and keep their sources identifiable.

## Collection priorities

| Collect | Include contrasting examples |
| --- | --- |
| Stairs, single steps and landings | Ramps, flat thresholds and striped floors |
| Faded and partially occluded crosswalks | Lane lines, light reflections and ordinary painted road markings |
| Broken or raised pavement | Intact paving, wet spots, shadows and patterned tiles |
| Road boundaries with faint, missing or obstructed curbs | Narrow walkways, driveways, unmarked shoulders and parked vehicles |

Seek different routes, angles and lighting. A burst of neighboring frames can add little new information. Record camera type, session, route group and source ID privately. Keep images, personal details, raw locations and frame-level review files outside Git.

## From capture to evaluation

1. **Inventory and split.** Keep raw originals. Remove duplicate captures and group neighboring frames, repeated views and every derivative of the same source together. Assign groups to training, validation or a locked final test before tuning. Check incoming datasets against the reserved routes when merging. The reused Manila development frames stay out of the final test.
2. **Prepare phone images.** Version the crop, resize, compression and any other transformations. Check framing and quality against real ESP32-CAM samples. Mark transformed phone images as phone-derived. Keep genuine glasses-camera footage separate in the results and reserve a new real-device route for final evaluation.
3. **Generate draft masks.** Annotate the prepared images. If geometry changes later, apply the identical transform to the masks with nearest-neighbor sampling. Log the annotation model, mapping and version. Preserve both draft and corrected masks. Check [class boundaries](PATHCLEAR_ANNOTATION_GUIDE.md), especially background (10 in the Manila experiment) versus ignore (255).
4. **Review evaluation labels first.** Have people correct the validation masks without seeing candidate predictions. Resolve ambiguous curbs and check every rare-class example, including objects the auto-labeler omitted. Independently review and lock final-test labels. Keep this test out of model selection.
5. **Run the optional early experiment.** A separate exploratory run can use draft training masks while the team reviews the rest. Score it against the same human-reviewed validation set as the controls. Keep the normal reviewed-label checks intact. If only draft validation masks exist, report a pipeline check or agreement with the auto-labeler.
6. **Repeat after human correction.** Use identical training images, initialization, seed, transformations, epoch budget and selection rule. Change only the mask version. If data were added, report that as a separate experiment.
7. **Choose and evaluate.** Use validation results to choose the checkpoint and thresholds. Evaluate the fixed choice on the untouched final routes once. Report camera source, number of independent routes and support for each class. Benchmark the exported model on the target Android phone separately.

## Proposed comparison

| Run | Starting point and training labels | Question |
| --- | --- | --- |
| Reference | Frozen V1 and archived V4/V5 on reviewed validation frames | How well do existing models transfer? |
| Draft | Same public start, V4 training settings, draft training masks | What does auto-annotation alone provide? |
| Reviewed | Identical to Draft with corrected masks for the same images | What changes because of human review? |
| Expanded | Same recipe plus additional reviewed local datasets | Does adding other routes improve transfer? |

Use a fresh classifier and the same staged training recipe in each paired run. Do not initialize the reviewed run from the draft-trained checkpoint. Check for overlap with the old Manila training set before using the archived models as controls. The original V1 supports the seven-class comparison only.

For each run, record dataset and split versions, training and evaluation label status, model source, commit, seed and selected epoch. Report seven-class mIoU, eleven-class mIoU where defined, per-class IoU and support, both road/sidewalk error directions and sidewalk recall. Break down results by route and real versus phone-derived capture. Record Android median and p95 end-to-end latency, memory and sustained throughput with audio guidance disabled.

This is a plan. The archived scripts reproduce a fixed 378-image experiment. They require a separate configuration for the expanded dataset.
