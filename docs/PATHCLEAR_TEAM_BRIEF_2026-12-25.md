# PathClear team brief

25 December 2026 | Training results and proposed fieldwork

## What we learned from training

The 842-view model is our strongest mixed-data benchmark so far.
The original 302-image model still labels less road as sidewalk.

### On the same 39 ESP32 street images

| Local training set | Overall mIoU ↑ | Road error ↓ | Sidewalk recall ↑ |
|---|---:|---:|---:|
| Model 3, 302 ESP32 | 26.71% | 25.09% | 65.49% |
| A842, add 540 phone views | 27.95% | 29.68% | 72.34% |
| C890, add Indoor to A842 | 27.43% | 31.14% | 72.76% |
| B942, add BGC to A842 | 27.55% | 34.94% | 68.34% |
| D990, both with balanced repeats | 26.54% | 44.68% | 75.60% |

Overall mIoU measures the average overlap between predictions and labels across 11 classes.
Road error counts the share of road pixels called sidewalk.
Recall measures how much real sidewalk the model finds.
Model 3 is one checkpoint and the other rows average two runs each.

### What changed between the datasets

The 842 group combines 302 ESP32 frames with 540 phone views.
The full 990 adds 100 BGC and 48 Indoor views.
Those 990 views come from just 729 photos because some photos produced two overlapping crops.
We should prioritize different places and hazards over extra crops of the same scene.

### Why we want new data

**The indoor question remains open.**
Adding 48 Indoor views lowered the average outdoor score by 0.52 points.
We never measured these models on a dedicated set of indoor ESP32 images.
A corridor without a road is valid training data.

**Better camera matching had mixed results.**
On 990 views, the current, revised and randomized versions scored 25.53%, 25.70% and 26.02% on the development test.
Randomizing the matching strength raised road error from 42.95% to 46.82%.

**We need stronger labels and broader coverage.**
Only two test frames show labeled stairs and only one shows uneven pavement.
The same two routes appear in training and evaluation.
These results cannot establish real-world readiness.

## What we should collect

I propose 800 new ESP32 images and 500 phone photos after quality checks.
Count each original capture once, even if we later make two crops.

### Proposed targets for the whole team

| Camera and purpose | Outdoor | Indoor | Total |
|---|---:|---:|---:|
| ESP32 training | 420 | 120 | 540 |
| ESP32 validation | 80 | 40 | 120 |
| ESP32 final test | 100 | 40 | 140 |
| ESP32 subtotal | 600 | 200 | 800 |
| Phone training only | 350 | 150 | 500 |
| All new captures | 950 | 350 | 1,300 |

**For every 100 phone photos, aim for 70 outdoors and 30 indoors.**
Use training locations only.
At 400 photos this means 280 outdoors and 120 indoors, or 420 and 180 at 600.

### Assign locations before anyone collects

| ESP32 split | Outdoor routes | Indoor buildings |
|---|---|---|
| Training | 6 routes × 70 | 2 buildings × 60 |
| Validation | 2 other routes × 40 | 2 other buildings × 20 |
| Final test | 2 unseen routes × 50 | 2 unseen buildings × 20 |

Keep each location in one split across all cameras.
Check new locations against our previous footage.
Use validation to choose the model and keep final-test images sealed until the choice is locked.

### One decision for our group

The above plan assumes access to separate indoor venues.
Our earlier research plan describes four outdoor sites and one indoor site.
If we must keep that design, an alternative is 150 ESP32 images per outdoor site and 200 at the indoor site, rotating the held-out site.
One building alone cannot show how well indoor training transfers to another building.
Confirm the site design and daylight/infrared requirements before assigning quotas.

## How we should work

Manual review and collection can proceed together once we agree on annotation rules and reserve evaluation locations.

### Before the first batch

**Agree on floor labels.**
Two people should label the same small set of indoor and outdoor photos independently, then reconcile differences.
Decide whether designated indoor walking surfaces share ID 1 with sidewalks.
Use the 11-class mapping with Background 10 and Ignore 255.

**Set up a shared capture log.**
Record site, route or building, camera, date, session, lighting, environment, split, filename and any paired capture ID.
Keep both camera views, daylight and infrared pairs, nearby frames and overlapping crops together.

### While collecting and reviewing

- **Outdoors** · Include curbs, roads without sidewalks, crossings, broken paving, steps, obstructions and crowded paths.
- **Indoors** · Include corridors, lobbies, stairs, landings, obstacles, shiny tiles, ramps and difficult lighting.
- **Both** · Include ordinary clear paths and intact surfaces that resemble hazards.
  Avoid repeated near-identical shots.
- **Camera setup** · Use the intended ESP32 mounting angle and height.
  Keep landscape phone originals without filters or digital zoom.
- **Review** · Inspect boundary errors, missing hazards and inconsistent overlapping crops.
  Save corrections separately and record why each rejected image was excluded.

### What happens after review

1. Retrain the 302, 842 and 990 groups on the same images before and after label corrections.
2. Compare expanded ESP32 training alone, with selected phone photos and with all eligible phone photos.
3. Check indoor and outdoor results separately, including road errors, sidewalk recall and individual hazards.
4. Lock the model before final testing, then check latency and prediction stability on the device.

[Detailed experiment record](PATHCLEAR_EXPERIMENTS_2026-12-25.md)
