# PathClear training experiments and collection plan

25 December 2026 | Fast-SCNN semantic segmentation | Research record

[Team brief and field checklist](PATHCLEAR_TEAM_BRIEF_2026-12-25.md)

## Where I stand

I would pause further tuning on the same images and move to manual label review and new camera captures.
I use **A842 as the mixed-data benchmark** and **Model 3 as the original ESP32-only local benchmark**.
Both also used Cityscapes data.
A842 averaged **27.95%** development-test mIoU across two seeds, compared with **26.71%** for the original Model 3 checkpoint and **26.54%** for the two-seed balanced 990 experiment.
Model 3 mislabeled less road as sidewalk than A842, 25.09% versus 29.68%.
I have no independent final test or evidence that any model is ready for navigation.

My most important unanswered question is how much the model gains from **better labels and new scenes**.
I also need real indoor evaluation before judging whether more indoor training helps.
The [collection plan](#proposed-collection-plan) is a proposal for the group to review.

## How I read the scores

- **mIoU** averages the overlap between predictions and reference masks across classes, giving each class equal weight.
- **Road error** is the percentage of labeled road pixels predicted as sidewalk, pooled across frames.
  Lower is better.
- **Sidewalk recall** is the percentage of labeled sidewalk pixels recovered.
  **Precision** is the percentage of predicted sidewalk pixels that agree with the labels.
- Unless specified, numbers are percentages, local mIoU uses 11 classes, and test means the reused 39-frame ESP32 development test.
  I use percentage points for differences.
- A view is a training crop or a complete image.
  Two overlapping crops from one photo share most of their context.
- A seed sets the random choices for a run.
  Two seeds help me see variation, but neither measures generalization to a new location.

### The common local evaluation

| Route | ESP32 training | Validation | Development test |
|---|---:|---:|---:|
| España | 187 | 24 | 25 |
| Binondo | 115 | 13 | 14 |
| Total | 302 | 37 | 39 |

I separated groups of frames from the same walk.
Both routes occur in all three partitions, so the results measure performance on other stretches of familiar routes.
I used validation for checkpoint selection and repeatedly compared locked checkpoints on the development test.
I will keep these 76 evaluation frames as historical references.
Only two frames with stairs and one with uneven pavement appear in each evaluation split.
A single example can change a hazard score materially.

## 1. Cityscapes foundation and the first local models

| Experiment | Result | What I learned |
|---|---|---|
| Original 19-class Cityscapes baseline | Best epoch 19 of 20, 42.30 mIoU and 88.67 pixel accuracy | Large areas dominate pixel accuracy. |
| Five Philippine internet photos | Visual check only | Without masks I could inspect predictions but could not measure local accuracy. |
| September adaptation, seven supported classes | 67.63 at epoch 1, 68.56 at 11, 68.60 at 16 | Gains after epoch 11 were about 0.04 points. |
| Same seven-class comparison on 500 Cityscapes images | Remapped baseline 63.39 versus epoch 11 at 68.56 | The comparable gain was 5.17 points. |
| Model 1, train 142 Binondo and validate 237 España | Local 12.99 before adaptation to 21.45 after, Cityscapes 61.47 | Local training transferred to a different route. |
| Model 2, train 236 España and validate 142 Binondo | Local 9.59 to 19.26, Cityscapes 62.53 | The direction mattered. Training counts and validation scenes also changed. |
| Model 3, both routes | 25.03 validation, 26.71 development test, Cityscapes 62.26 | Combining both routes gave a useful reference on held-out stretches. |

I exported the September epoch-16 model as float32 TFLite for integration testing.
The reverse and combined pilots excluded reserved España filename 000044.
The initial pilot had included it in validation.
The Manila Cityscapes numbers in the last three rows cover eight supported classes.
I keep the September and Manila protocols separate.

### Model 3 strategy

I start independent staged experiments with the 11-output Cityscapes checkpoint before local adaptation.
I compare ordinary and hazard-weighted classifier training from the same initial weights, refine classifier blocks from the best selection and then fine-tune the backbone with batch normalization frozen.
I replay Cityscapes examples from a pool of 284, repeat hazard views and select by 80% local validation mIoU plus 20% supported-class mIoU on 90 Cityscapes images.
The percentages weight the score, not the training split.
The staged 990 implementation caps the stages at 5, 5, 6 and 6 epochs with patience 2.
Its full stage uses 1,830 local draws including repeats and 915 Cityscapes draws per epoch.
The full-stage learning rate is 0.00003, with weights 18 for stairs, 5 for crosswalk and 18 for uneven pavement.
I use the archived mapping with Background 10 and Ignore 255.
The older ten-class guide needs reconciliation before anyone exports a new batch.

## 2. Road audit and Model 4

Model 3 labeled 667,358 of 2,659,395 test road pixels as sidewalk.
The error ranged from 12.70% to 49.85% across four stretches.
I reviewed 35 flagged frames and changed 10 training masks for road and sidewalk.
I then ran five independent three-epoch continuations of Model 3, all with the same update budget.
These runs started from Model 3, unlike the later fresh Cityscapes comparisons.

| Variant | Change | Validation mIoU | Validation road error ↓ | Validation recall ↑ |
|---|---|---:|---:|---:|
| Control | More training on prior masks | 26.29 | 24.00 | 59.15 |
| 4A | Corrected masks | 26.18 | 26.42 | 60.92 |
| 4B | Corrected masks and extra difficult streets | 26.05 | 27.75 | 62.47 |
| 4C | Corrected masks and extra cost for sidewalk predictions on road | 26.28 | 22.86 | 58.28 |
| 4D | Combined changes and uncertainty rule | 25.66 | 20.74 | 58.44 |

The control improved with extra training, so I cannot credit the mask edits alone.
I selected 4D on validation and compared its predictions with and without withholding close calls.
The rule withheld a leading sidewalk prediction when its probability was below 1.35 times the road probability.

| Development test | mIoU | Road error ↓ | Recall ↑ | Pixels withheld |
|---|---:|---:|---:|---:|
| Model 3 | 26.71 | 25.09 | 65.49 | 0.00 |
| 4D raw | 27.15 | 19.85 | 60.87 | 0.00 |
| 4D with rule | 26.86 | 15.34 | 53.06 | 1.71 |

The rule reduced road errors but cost 12.43 recall points relative to Model 3.
I retained Model 3 as the original reference.
I counted withheld pixels as misses.

## 3. How much did more local data help?

I ran four nested ESP32 training sizes with three seeds each and short local fine-tuning.
I kept the same 37 validation frames.

| Frames | Three passes mIoU | 906 updates mIoU, mean ± sample SD | Road error at 906 | Recall at 906 |
|---|---:|---:|---:|---:|
| 75 | 17.66 | 22.04 ± 0.96 | 19.39 | 40.58 |
| 150 | 20.34 | 22.14 ± 0.71 | 22.69 | 44.80 |
| 225 | 21.39 | 22.26 ± 0.57 | 23.13 | 45.93 |
| 302 | 22.40 | 22.40 ± 0.22 | 26.45 | 48.03 |

The 75-to-302 gain was 4.74 points at three passes but only 0.36 at equal updates.
The smallest subset already represented 13 of 14 training scene groups.
None of the 12 final checkpoints predicted stairs, crosswalk or uneven pavement on validation.
I would prioritize different physical examples and reliable labels over adjacent frames.

## 4. Data audit and withdrawn results

I reconciled seven CVAT exports with the original 378 Manila pairs.
I recovered 11 General photos from the clean image archive and counted a shared BGC/Indoor file once.
The 428 unique phone photos produced 689 views, including 261 overlapping crop pairs.
I found no exact repeated RGB frames in the merged inventory of 1,067.
All 24 flagged similar pairs stayed within groups, though unknown sessions limit that check.

I found unlabeled active pixels in 184 phone views.
I quarantined T13_006 with 55,605 of the 59,276 unlabeled active pixels.
That left 688 eligible phone views from 427 photos, plus 302 ESP32 training frames.
The resulting **990 views came from 729 source photos**.
The full inventory also contains 37 validation, 39 development-test and one quarantined view.
I kept black padding and uncertain pixels out of the loss.

| Training source | Views |
|---|---:|
| España and Binondo | 302 |
| Serrato | 520 |
| General | 11 |
| LRT | 9 |
| BGC | 100 |
| Indoor | 48 |

Automatic checks found no malformed or conflicting within-view masks.
Across the overlapping bands of paired crops, 13.81% of mutually labeled pixels disagreed.
Thirty-five pairs had at least 1,000 direct Road/Sidewalk swaps.
Some disagreements reflect boundaries or rounding.
I flagged 166 views from 112 photos for priority review, including 135 repeated hazard views.
A flag is a reason to inspect the source, not a reason to discard it.

**Withdrawn comparisons**

A temporary cache wrote same-named PNG masks over phone photos.
I exclude the original 23.19% validation score, the apparent 4.79% to 22.02% BGC change and the affected phone site runs.
I used separate image and mask folders and verified both hashes after staging for the corrected comparisons.

## 5. Clean images, current matching and staged training

I compared resized phone crops with their matched versions using identical masks, order and seed 42.
Both short runs received 2,970 updates from Cityscapes.
The selected staged 990 model used the longer Model 3 recipe.

| Method | Validation mIoU | Test mIoU | Test road error ↓ | Test recall ↑ |
|---|---:|---:|---:|---:|
| Clean 990, short | 21.08 | 22.22 | 55.25 | 71.31 |
| Matched 990, short | 21.20 | 21.93 | 58.68 | 72.75 |
| Matched 990, staged | 27.85 | 25.42 | 43.67 | 76.65 |

Matching gained 0.12 validation points in the short run and lost ground on the development test.
The staged run improved on the short one, but both recipe and budget changed.
I traced about 87% of the staged 990 model’s additional road errors relative to Model 3 to two España stretches, E093 and E308.
I also found 260 Serrato photos supplied 1,076 of the 1,830 local draws per full epoch.
A few routes and repeated sources can dominate the aggregate.

### Site pilots and fixed models

At 906 updates each, the three exploratory site exclusions gave clean versus matched test mIoU of 21.97 versus 22.03 for BGC, 17.47 versus 17.57 for Binondo and 19.36 versus 19.39 for España.
All six checkpoints scored zero on the three hazard classes.
Only the input preparation at evaluation changed for BGC apart from training variability.
The profile used previous Manila images, which indirectly exposed the other two routes.

With fixed weights on the same 100 BGC photos, clean versus matched mIoU was 15.51 versus 15.21 for Cityscapes initialization, 23.40 versus 23.71 for Model 3 and 22.65 versus 22.89 for gated 4D.
The small changes went in both directions.
These phone results do not establish live camera performance.

## 6. Camera mix, sampling and route familiarity

I tested a mixed validation set of 37 ESP32 and 48 Indoor phone views, and a mixed test of 39 ESP32 and 100 BGC phone views.
I pooled pixel counts, so each camera did not have equal weight.
The following models excluded the added phone panels from training.

| Model | Mixed validation | Mixed test | ESP32 test | BGC phone test |
|---|---:|---:|---:|---:|
| Model 3 | 23.24 | 25.50 | 26.71 | 23.71 |
| Gated 4D | 23.18 | 24.83 | 26.86 | 22.89 |
| Short ESP32-only | 23.89 | 26.23 | 26.96 | 24.44 |
| Short M_842 | 21.59 | 24.69 | 24.23 | 23.41 |
| Staged842 | 25.09 | 31.13 | 27.63 | 30.74 |

The staged 842 checkpoint gained 0.92 points on ESP32 and 7.03 on BGC over Model 3.
Model 3 also predates ten training-mask corrections and had a different update count.
I exclude the staged 990 mixed-test score of 37.73 from held-out comparisons because all 100 BGC photos had been used for training.
The same issue affects its 48 Indoor validation photos.
There is still no clean indoor ESP32 evaluation in this experiment.

### Fixed budget and ordering

I used separate short runs of 2,970 updates each from Cityscapes at seed 42.
The last three columns refer to the ESP32 development test.

| Sampling | Validation mIoU | Test mIoU | Road error ↓ | Recall ↑ |
|---|---:|---:|---:|---:|
| ESP32 only | 26.37 | 26.96 | 18.06 | 48.43 |
| All 990 mixed | 21.17 | 21.95 | 58.61 | 72.66 |
| Equal camera draws | 23.92 | 25.18 | 34.03 | 64.19 |
| Finish on ESP32 | 24.40 | 25.97 | 25.86 | 55.34 |
| Same finish-run examples shuffled | 24.14 | 25.62 | 21.07 | 53.52 |

Equal camera sampling improved test mIoU by 3.23 points over the unbalanced mixture.
Finishing on ESP32 changed mIoU only slightly versus shuffling the same examples.
The ESP32-only run had the lowest road error here but missed over half the labeled sidewalk.

### Familiar versus excluded routes

| Test route | ESP32 only, familiar to excluded | Mixed, familiar to excluded |
|---|---:|---:|
| Binondo | 22.30 to 20.83 | 17.42 to 16.55 |
| España | 27.81 to 25.44 | 22.86 to 19.57 |

I removed the evaluated route from both training and validation for each exclusion fit.
All four scores fell.
I cannot isolate location from changes in diversity and repeat counts, and the phone profile had indirect exposure to both routes.
This is why I want genuinely new test sites.

## 7. Which training groups helped?

I compared four staged configurations with seeds 42 and 73, using the same budget per epoch.
Early stopping could change total updates.
All include 302 ESP32 images and 540 phone views from Serrato, General and LRT.
A842 excludes the BGC and Indoor folders.
D990 also changes how often hazard views repeat to balance road and sidewalk pixel counts.
Only validation mIoU comes from validation in the next two tables.

| Configuration | Validation | Test | Road error ↓ | Recall ↑ | Precision ↑ | Stairs IoU | Crosswalk IoU | Uneven IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A842, base | 27.39 | 27.95 | 29.68 | 72.34 | 53.03 | 5.20 | 8.27 | 0.00 |
| B942, add BGC | 28.47 | 27.55 | 34.94 | 68.34 | 50.28 | 3.95 | 10.15 | 0.00 |
| C890, add Indoor | 27.54 | 27.43 | 31.14 | 72.76 | 51.80 | 3.36 | 6.50 | 0.00 |
| D990, both and balanced repeats | 27.59 | 26.54 | 44.68 | 75.60 | 48.44 | 2.30 | 9.22 | 0.00 |

| Individual test mIoU | A842 | B942 | C890 | D990 |
|---|---:|---:|---:|---:|
| Seed 42 | 28.17 | 27.83 | 28.12 | 26.56 |
| Seed 73 | 27.73 | 27.27 | 26.74 | 26.53 |

A842 led on development-test mIoU in both seeds, while B942 led on mean validation mIoU.
The 28.17 checkpoint is the highest single score in this comparison.
I use the 27.95 mean to describe repeat performance.
I would avoid picking deployment weights by searching these test scores.

### Can indoor photos hurt outdoor predictions?

A842 to C890 is the closest available comparison.
Adding the 48 Indoor views coincided with a 0.52-point drop in mean outdoor test mIoU and a 1.46-point increase in road error.
The test mIoU differences were only 0.05 at seed 42 and 0.99 at seed 73.
The road error actually fell at seed 42 and rose at seed 73.
The number of ESP32 draws also changed.

Of the 48 Indoor views, 41 had no labeled road, 46 contained sidewalk and 17 contained stairs.
Road accounted for 0.46% of labeled pixels and sidewalk 17.58%, versus 12.24% and 12.62% across A842.
The folder includes entrances and outdoor views, so I need to classify actual environments before further analysis.
A corridor with no road can be a valid example.
The risk is reducing road-boundary practice or labeling similar walking surfaces inconsistently.
I cannot conclude that indoor data caused the change or that it helped indoors.
The BGC addition also raised mean road error, and no experiment has isolated automatic label quality as the cause.

## 8. Matching phone images to the camera

I paired seven street views after removing one duplicate upload.
The earlier profile used 302 Manila training JPEGs whose original camera model was undocumented in the profile.
I reproduced the archived clean and matched pixels for four BGC examples.
For the supplied phone samples I cropped 128 rows from the top of 2048 × 1152 and resized to 800 × 400.
The existing blur cap of 0.55 px was reached in all seven.
Across the training data, 677 of 688 matched phone views exceeded the reference 90th percentile on a grayscale fine-detail measure after excluding padding.
Texture and scene content affect this measure.

I grouped related views and held each group out while fitting its preview.
The average absolute gap from the ESP32 fell from 3.53 to 0.32 for fine detail, 9.90 to 1.94 for edge strength and 16.82 to 2.16 for color spread.
The contrast gap grew from 27.86 to 34.43.
These are exploratory image statistics from seven street pairs with different viewpoints.
The same examples guided development, so I cannot infer accuracy from those changes.

### Fresh three-way replay on 990 views

I kept masks, splits, initialization, seed 42 and sample order for shared epochs fixed.
I changed only the 688 phone views and restored padding on 522 views.
A used the original matching, B used the seven-pair V2 profile with 2 px blur, and C used a single uniform draw per source photo for all crops and epochs.
C varied blur between 0.55 and 2 px and interpolated tone and color adjustments from identity to V2 with V2 JPEG settings throughout.
I selected full-network epoch 5 for A and 6 for B and C.

| Method | Validation | Test | Road error ↓ | Recall ↑ | Precision ↑ | Stairs IoU | Crosswalk IoU | Uneven IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A current | 27.96 | 25.53 | 42.95 | 76.30 | 46.94 | 2.19 | 2.97 | 0.00 |
| B V2 | 26.32 | 25.70 | 45.13 | 75.93 | 47.37 | 0.00 | 12.24 | 0.03 |
| C randomized | 27.62 | 26.02 | 46.82 | 79.13 | 46.64 | 0.50 | 2.70 | 0.02 |

C gained 0.49 test points over A but increased road error by 3.87 points.
B’s crosswalk score increased on test while decreasing on validation.
I see no consistent advantage across metrics from this single seed.
I would keep the current preprocessing fixed for the label review experiments.
The first CUDA attempt stopped before training and the initial comparison stopped before scoring.
I restarted from Cityscapes and verified the successful comparison against the locked checkpoints and TensorBoard.

## Proposed collection plan

I propose **800 retained ESP32 frames and 500 retained phone photos** after removing duplicates and unusable captures.
These are planning targets, not a proven optimal ratio or a change to the approved thesis protocol.
I count distinct captures before crops, color variants or augmentation.
I reserve 260 new ESP32 frames for evaluation, including 80 indoors, so I can measure the environment missing from the original comparison.

| New captures | Outdoor | Indoor | Total | Example allocation across separate places |
|---|---:|---:|---:|---|
| ESP32 training | 420 | 120 | 540 | 6 routes × 70 and 2 buildings × 60 |
| ESP32 validation | 80 | 40 | 120 | 2 other routes × 40 and 2 other buildings × 20 |
| ESP32 final test | 100 | 40 | 140 | 2 unseen routes × 50 and 2 unseen buildings × 20 |
| ESP32 subtotal | 600 | 200 | 800 | 10 outdoor routes and 6 indoor buildings |
| Phone training only | 350 | 150 | 500 | Training places only, 70 outdoor and 30 indoor per 100 |
| All new captures | 950 | 350 | 1,300 | 1,040 training, 120 validation, 140 final test |

If the phone total changes, I would keep the 70/30 outdoor/indoor target.
For 400 photos that means 280/120 and for 600 it means 420/180.
I give phone collection a little more indoor coverage to target steps, obstacles and difficult flooring.
No phone capture contributes to the new deployment scores.

With all eligible existing training views retained and one view per new capture, I would have 842 ESP32 training frames plus 1,188 phone views, or 2,030 training views.
The future 842 ESP32-only set is different from historical A842, which includes 540 phone views.
I would avoid naming future runs by count alone.
I will keep the 37/39 legacy panels separate from the new 120/140.

### Fit with the thesis design

The project audit describes four outdoor sites and one indoor site, paired daylight and infrared capture on the NoIR device, and a separate five-site leave-one-site-out study.
I need to confirm the current protocol with the group before assigning locations.
The fixed split above assumes access to more independent sites and is a proposed development design.

If the five sites are mandatory, I propose a separate **150 ESP32 frames at each of four outdoor sites and 200 at the indoor site**.
In each fold I would hold one whole site out, use a different site or grouped sessions from the remaining sites for validation, and train on the rest.
I would exclude phone photos and calibration material from the held-out sites.
I would not also claim an untouched 140-frame test from that same rotation.
With just one indoor site, its held-out fold measures transfer to indoors without indoor-site training.
Other folds cannot establish transfer from one building to a new building.
If indoor training and independent indoor validation and testing are essential, I would secure at least three distinct indoor venues or report the weaker same-building session design explicitly.
For paired captures, I count daylight and infrared frames separately but track the pair as one scene and keep it together.
I would confirm whether the paper counts pairs or individual frames before using these quotas.

### Fieldwork and review

1. I will map existing photo IDs to physical routes, buildings and sessions before assigning new sites.
   I will keep an entire site, adjoining entrances, bursts, duplicate views, crops and corresponding phone/ESP32 or daylight/IR pairs together.
   I will check old training, holdout and calibration material for overlap.
2. I will use the intended ESP32 mounting height, angle and settings, and record camera, site ID, session, time, light, capture mode, pair ID, split and source filename.
   I will label each frame outdoor, indoor or transition and define one reporting group per transition in advance.
   For phones I will keep landscape originals without digital zoom or filters.
3. Outdoors I will seek curbs, missing sidewalks, road edges, crossings, damaged pavement, crowds, steps and intact surfaces that look damaged.
   Indoors I will include separate stairways and landings, corridors, lobbies, obstacles, glare, ramps and floor patterns that resemble steps.
   I will keep typical walking sequences in evaluation and report deliberately enriched hazard examples separately.
4. I will agree on visible pedestrian floor versus sidewalk, steps versus ramps, and Background 10 versus Ignore 255 before bulk edits.
   My proposal for the existing model is to use ID 1 for clearly designated pedestrian walking surfaces indoors and outdoors and document this expanded meaning.
   I will not infer a sidewalk from empty floor space or label a road where none exists.
   I will have two people independently label a small indoor/outdoor pilot, resolve disagreements and then apply the rule consistently across cameras.
5. I will preserve raw exports and version corrected masks, record keep/fix/exclude reasons and compare overlapping crops.
   I will start with the flagged views, including T14_160, T16_110 and T14_114/115, then review all eligible images.
   I will keep valid difficult scenes and audit BGC curb edges and Indoor floor labels.
   I will freeze independently checked evaluation labels and keep final-test examples away from training, calibration and selection.

## Retraining and evaluation sequence

1. **Measure annotation changes**
   I will rerun matched before/after training masks for the 302, 842 and 990 cohorts on identical IDs with the same evaluation masks, processing, draws and budgets within each pair.
   If evaluation labels change, I will rescore both sides on the same corrected version and retain the original scores separately.
   I will log changes to hazard repeats and test curation separately from label correction.
2. **Measure camera and scene coverage**
   I will compare expanded ESP32-only, ESP32 plus a reviewed phone subset, and ESP32 plus all eligible reviewed phone data.
   I will keep the same fresh initialization, stage budgets, source grouping and multiple paired seeds, starting with 42 and 73.
   I will compare outdoor-only training with added indoor training at matched budgets and report the actual sampling share by environment.
3. **Choose on validation**
   I will report ESP32 indoor and outdoor scores separately, include a predeclared equal-environment summary and show each site's results.
   I will record class support and mark absent classes as unavailable for that environment, with false positives reported separately.
   I will retain the legacy 11-class calculation for historical comparison.
   I will track road error outdoors, walking-surface precision and recall in both environments, stairs, obstacles, crossing and damage IoU, and errors on negative examples.
   I will agree on selection weights and acceptable trade-offs before fitting.
4. **Test once after selection**
   I will lock the checkpoint and inference rule, score the independent final panel and report results by site, environment and lighting.
   I will measure live latency, temporal consistency and failures on supervised recorded routes before drawing any deployment conclusions.

## Evidence index

I keep the numeric summaries here so the record remains readable without the local artifact folders.
The paths below are relative to the repository root.
The current ignore rules exclude `output/`.

| Evidence | Location |
|---|---|
| Original model and adaptation | [September comparison](PATHCLEAR_BASELINE_COMPARISON_2026-09-29.md), [epochs 12 to 16](PATHCLEAR_EPOCHS_12_16_2026-09-29.md), [internet check](PATHCLEAR_INTERNET_IMAGE_TEST_REPORT_2026-09-22.md) |
| Manila pilots and road audit | `output/manila_pilot_20261218/README.md`, `output/manila_reverse_20261218/README.md`, `output/manila_combined_20261218/README.md` and its `road_audit/` |
| Model 4 and size trials | `output/manila_model4_20261218/Results.md`, `output/manila_size_20261219/Results.md` |
| Pair audit and invalidation | `output/phone_20261221/Audit.md`, `output/phone_20261221/READ_FIRST_cache_correction.md` |
| Fixed splits and initialization | `output/staged990_20261222/protocol.json`, `output/manila_pilot_20261218/before_local.keras` |
| Short and staged camera comparisons | `output/camera_20261222/Results.md`, `output/staged990_20261222/Results.md`, `output/camera_study/Results.md` |
| Two-seed cohorts | `output/four_staged/Results.md`, `output/four_staged/comparison/results.csv` |
| Calibration and training | `output/street_camera_comparison/measurements.json`, `output/street_camera_v2/scores.csv`, `output/camera_v2_990/comparison/results.csv` |
| TensorBoard run filters | `SizeCurve`, `CameraPair`, `Compare990`, `CameraStudy/Scores`, `FourStaged/Means`, `CameraV2_990` |

The pre-local checkpoint SHA-256 is `e2f2e80f203535bbdf0cbd0d1899a91c179a1ee63eb0f5fc805f5d3fbea35a36`.
I keep original data and checkpoints unchanged.
