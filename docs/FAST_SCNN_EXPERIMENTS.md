# Fast-SCNN experiment record

**20 December 2026 · Preliminary research · Manila v4**

Use the public OpenMMLab Cityscapes checkpoint as the starting point for the next training run.
Keep the team's original model and its Cityscapes adaptation as controls.
V4 and V5 are offline research candidates. The current results do not establish readiness for pedestrian guidance.

[Reproduction instructions](../experiments/manila_v4/README.md) · [Scores by split](../experiments/manila_v4/comparison.csv) · [Next collection and benchmark](LOCAL_1K_PLAN.md)

## 1. Which starting weights transferred better?

The team trained the original 19-class Fast-SCNN on Cityscapes from scratch and retained epoch 19.
The [Cityscapes adaptation](PATHCLEAR_CITYSCAPES_STAGE_2026-09-29.md) used a ten-output classifier with seven active classes. The comparison uses its later epoch 16 checkpoint.
The public model also has 19 outputs. For the two 19-class models we took the highest-scoring class and mapped its ID to the shared taxonomy.

| Manila training | Team checkpoint | Public checkpoint | Difference in seven-class mIoU |
| --- | --- | --- | ---: |
| None | Original 17.28% | V1 41.11% | +23.83 points |
| None | Cityscapes adaptation 18.06% | V1 41.11% | +23.05 points |
| Matched local classifier training | Adapted features 31.42% | V2 48.35% | +16.92 points |

All three comparisons use the same 39 Manila development frames. Differences use unrounded scores.
The first comparison supports changing the starting checkpoint. The last shows the advantage persisted after fitting the same type of classifier to local data.
Comparing the original directly with V4 would combine the effects of checkpoint choice, Manila training and deeper fine-tuning.

### How to read the scores

- The 378 masks were all unreviewed. Train, validation and development splits contain 302, 37 and 39 images from 14, three and four scene groups. No recorded group crossed splits. Binondo and España appear in all three. Adjacent frames can be highly correlated.
- The CSV label `test` identifies a reused development split. Reserve an independent route for the final thesis evaluation. A single seed and provisional masks limit the conclusions.
- At 1024 × 512, seven-class mIoU averages pooled per-class IoU for road, sidewalk, person, vehicle, boundary, obstacle and vegetation. Other reference classes are excluded. Predictions outside these seven count as misses on retained pixels.
- Eleven-class mIoU adds stairs, crosswalk, uneven pavement and background. ID 255 is ignored. Undefined IoUs are excluded. The original remapped 63.39% and adapted 68.60% are **Cityscapes** results. A matched public-checkpoint evaluation on all 500 Cityscapes validation images is pending.

## 2. What did local training change?

V1 uses the public weights unchanged. V2 freezes the feature extractor and learns an 11-output classifier. V3, V4 and V5 each start from the same V2 epoch 4 checkpoint.

| Variant | Training change | Validation mIoU 7 | Development mIoU 7 | Development mIoU 11 | Road → sidewalk | Sidewalk → road | Sidewalk recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | Map public predictions | 39.15% | 41.11% | — | 3.85% | 37.02% | 12.53% |
| V2 | Fit local classifier | 45.61% | 48.35% | 31.26% | 22.67% | 22.67% | 41.79% |
| V3 | Also tune fusion and decoder | 49.15% | 53.98% | 34.54% | 24.22% | 20.17% | 61.35% |
| V4 | Also tune final global feature layer | 51.46% | **56.53%** | **36.18%** | 16.24% | 19.71% | **66.93%** |
| V5 | V4 layers with two loss changes | 51.48% | 54.47% | 35.10% | 7.22% | 39.44% | 45.81% |

The last three columns use development frames. Each arrow gives the percentage of reference pixels in the first class predicted as the second. Recall is the share of reference sidewalk pixels recognized correctly.

**V4 recognized more sidewalks.** V5 reduced road pixels labeled sidewalk by 9.02 percentage points relative to V4, while sidewalk recall fell by 21.12 points. V1's low road error accompanies 12.53% sidewalk recall, which makes the error rate alone a poor selection criterion.

**Three classes remain unresolved.** V4 and V5 each recorded 0% development IoU for all three. Only one development image had uneven pavement. Collect more independent examples before drawing class-level conclusions.

| Class | Training frames | Validation frames | Development frames |
| --- | ---: | ---: | ---: |
| Stairs | 16 | 2 | 2 |
| Crosswalk | 12 | 7 | 6 |
| Uneven pavement | 5 | 1 | 1 |

### Selection and diagnostics

- The three branches ran four more epochs with batch size six, fixed BatchNorm statistics and seed 20261220. V5 added a road-to-sidewalk penalty with weight 2 and increased the class weight cap from 5 to 12. Their individual effects remain unknown.
- The exploratory validation score was eleven-class mIoU minus 0.5 times road-to-sidewalk error and 0.1 times sidewalk-to-road error, all in percent. It selected V3 epoch 4, V4 epoch 4 and V5 epoch 3, ranking V5 first. The coefficients have no validated safety interpretation. V4 led on development mIoU. The split used matters.
- In a separate location check, classifiers trained on Binondo and evaluated on España mislabeled 71.25% of road pixels as sidewalk. The reverse direction gave 9.30%. Training sizes and scenes differed. Report results by route and camera source in the next round.

## 3. What can be tested on a phone?

Float16 V4 and V5 are the first candidates for offline Android tests. Both store about 2.85 MB of weights and kept over 99.8% pixel agreement with their respective PyTorch models on 37 validation images. V5 INT8 fell to 84.97% agreement and increased validation road-to-sidewalk error from 12.60% to 18.18%. Set it aside pending further work.

The recorded timings came from a cloud CPU. Android latency, memory and sustained performance remain unmeasured. The float models expect RGB in [0, 1] with shape [1, 512, 1024, 3]. They return 11 logits per pixel. Resolve background ID 10 explicitly before using the ten-class interface. Keep guidance disabled during benchmarking.
