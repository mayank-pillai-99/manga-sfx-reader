# Status

Phase 3, detector: done. The small detector does not beat the baseline end to end. Phase 4 has not started.

## Changes to the plan (2026-12-26)

- **Phase 5 is cut down to a rule-based linker. No learned linker will be built.** This follows from a Phase 2 finding. With the baseline detector and reader, perfect linking would add only 0.72 points end to end (48.62 to 49.34). The authors' learned linker adds 0.82, but gets 15 fewer words right: it gains by merging false detections, not by linking. Phase 3 checked this behind two more detectors, see "Linking, for Phase 5".
- **Every published number now carries its source and definition.** See the table below.
- **The end-to-end number always carries its 95% interval.**
- **No latency is reported yet.** The Phase 2 runs shared a GPU. It will be measured again, with nothing else running, in a later phase.

## Done

- Phase 0: repo scaffold, COO loader, demo shell, dataset facts confirmed.
- Phase 1: `sfxread-eval` command and hand-built unit tests for the metrics.
- Phase 2: the authors' released detector, reader and linker, run alone and chained on the 949 test pages, on an M3 Pro. Kaggle was not needed.
- Phase 3: a small detector trained on the 8,763 training pages, compared alone and chained with MTSv3 and DBNet++.
- Access: full Manga109 (2026 release) approved and downloaded on 2026-12-26. The zip's SHA-256 matches Hugging Face. It is not in git.

## Numbers

### Baseline: the authors' released models on the test split

From `scripts/score_baseline.py`, saved in `results/baseline.json`. "Alone" means the other stages are given as ground truth.

| Stage | Published | Source of the published number | Its exact definition | My rerun, alone | Chained |
|---|---|---|---|---|---|
| Detection Hmean | 68.0 (P 70.1, R 66.0) | Leaderboard in the COO GitHub README, MTSv3 row. Not in the paper. | One released checkpoint, test split. A region is found if IoU with a true polygon is above 0.5. Score above 0.4, then polygon NMS at 0.2 (their `MTSv3/COO_eval`). | 67.98 | 67.98 |
| Recognition accuracy | 81.2 | Leaderboard in the COO GitHub README, TRBA+2D row. Not in the paper. | One released checkpoint, all 6,765 true regions. Exact match of the whole text. Tall crops are turned if the **true** text has 3 or more characters. | 81.21, or 77.99 without that rule | 73.46, on the 4,461 matched regions, without that rule |
| Link Hmean | 70.2 (P 74.5, R 66.3) | Leaderboard in the COO GitHub README, M4C-COO row. Not in the paper. | One released checkpoint, true regions and true text. Right only with the same fragments in the same order. A repeated link counts each time (their `COO_PRHmean`). | 70.76, or 69.23 counting repeats once | 13.02, counting repeats once |
| **End-to-end Hmean** | none found | | A word is right if every fragment is found, in order, and the joined text is exact. | | **49.44** (P 51.43, R 47.60) |

"My rerun" means the authors' checkpoint, run by the code in `baseline/` and scored here with the published definition.

**The paper's own numbers are different, because they average three training runs:**

| Stage | Paper, average of 3 | Where | README, the one released model |
|---|---|---|---|
| Detection Hmean, MTS v3 with polygons | 67.8 | Table 2, line 4 | 68.0 |
| Recognition accuracy, TRBA with 2D attention | 81.0 | Table 3, line 8 | 81.2 |
| Link Hmean, M4C-COO | 72.7 | Table 4, line 2 | 70.2 |

**Why 68.0 here and 72.9 elsewhere.** They are two different models, not two measurements of one.

- 72.9 (P 90.8, R 60.9) is DBNet++, on the same README leaderboard, added after the paper. The ECCV paper does not test DBNet++ and does not contain 72.9.
- 68.0 is MTSv3, the detector the paper does test. Both rows are given as detection P, R and Hmean on COO.
- The README does not say which image size or score threshold DBNet++ used, and those change the result a lot:

| DBNet++ checkpoint, my rerun on all 949 test pages | P | R | Hmean |
|---|---|---|---|
| README leaderboard (settings not stated) | 90.8 | 60.9 | 72.9 |
| Default size and score threshold of the public DBNet++ demo (short side 736, score 0.6) | 91.1 | 58.3 | 71.1 |
| Settings chosen on 178 validation pages (short side 1152, score 0.45) | 87.50 | 74.78 | **80.64** |

The published figure was not reproduced exactly. The demo defaults land 1.8 points below it, so it probably came from a similar small image size, but that is a guess.

**Correction to Phase 2.** Phase 2 treated the DBNet++ weights as unavailable. They can be downloaded, so the Phase 2 baseline chained MTSv3, not the authors' strongest detector. DBNet++ is now a second, harder baseline. MTSv3 ran with the authors' own settings, while DBNet++ had its size and thresholds chosen on validation here, so part of the gap between them may be tuning.

The 95% interval for end to end is 47.7 to 51.1, resampling pages.

- **Label hint:** the authors' test loader turns a tall crop by 90 degrees when its true text has 3 or more characters. The paper states this. A real system cannot know it, so the chain runs without it. It is worth 3.22 points.
- **Counting:** the authors count a repeated link prediction as correct each time. This repo counts it once.

End-to-end Hmean as real stages replace perfect ones:

| Stages | Hmean |
|---|---|
| Everything perfect | 100 |
| Real detector | 67.23 |
| Real detector and reader | 49.34 |
| Real detector, reader and linker | 49.44 |
| Real detector and reader, no linker at all | 48.62 |

What each stage loses to the one before it:

- **Reader:** on the same 4,461 regions, accuracy falls from 79.13 on true crops to 73.46 on detected crops.
- **Linker:** Hmean falls from 69.23 (true regions and text) to 52.60 (true regions, read text) to 13.02 (detected regions, read text).
- Only 54 of the 177 true links have every fragment detected.
- Of the 6,576 words, 2,246 are lost at detection, 1,152 at reading and 48 at linking.

**The linker's gain is not from linking.** It adds 0.82 points (95% interval 0.55 to 1.07) but makes 15 fewer words correct. It gains because it joins false detections together, which leaves 274 fewer wrong words to count. Of the 253 links it makes, 196 include a false detection and 28 are correct.

Not measured properly yet: latency. Some runs shared the GPU, so the times in the output files are not usable.

### Phase 3: detectors compared

From `scripts/score_detectors.py`, saved in `results/detectors.json`. All 949 test pages. The authors' reader and linker run behind each detector. Brackets are 95% intervals, resampling pages.

| Detector | Detection P | R | Hmean | Reading, on the regions it found | End-to-end Hmean | Words right, of 6,576 |
|---|---|---|---|---|---|---|
| MTSv3 (Phase 2 baseline) | 70.14 | 65.94 | 67.98 [66.33, 69.42] | 73.46 | 49.44 [47.68, 51.06] | 3,130 |
| Small detector (this repo) | 82.57 | 60.93 | 70.12 [68.28, 71.85] | 71.96 | **49.25** [47.39, 51.18] | 2,810 |
| DBNet++ (authors' leaderboard) | 87.50 | 74.78 | 80.64 [79.07, 81.96] | 75.88 | **60.05** [58.12, 61.94] | 3,665 |

- **The small detector gains 2.14 points alone and nothing in the chain.** Alone the gain over MTSv3 is 95% [0.53, 3.79]. End to end the difference is -0.19, 95% [-1.66, 1.27], so it is a tie.
- **It gets 320 fewer words right than MTSv3.** Its Hmean holds up only because it also outputs 930 fewer wrong words (2,026 against 2,956). It finds fewer true regions (4,122 against 4,461) and the reader does slightly worse on them.
- **It is far behind DBNet++:** 10.52 points alone, and 10.81 end to end, 95% [9.53, 11.97].
- **The authors' strongest chain is DBNet++, at 60.05, not the 49.44 of Phase 2.** Only the detector changed.
- **Tuning:** the small detector and DBNet++ had thresholds chosen on validation. MTSv3 ran at the authors' own 0.4. Raising that threshold only lowers its score (67.80 at 0.45, 66.91 at 0.5). Lower values were not tried.

The small detector:

- DBNet-style, ImageNet ResNet-18 backbone, 11.5M parameters, written here.
- 20 epochs at batch 8 on 640-pixel crops, 2.9 hours on an M3 Pro. No paid GPU, and the budget did not run out.
- Images and labels both come from the zip, so PrayerHaNemurenai (98 pages) uses its rescaled labels.
- Weights are from epoch 18, the best on a third of the validation pages. Thresholds were chosen on all 890 validation pages (Hmean 71.58 there). Test was run once.
- On those validation pages the score rose only 1.2 points from epoch 16 to 18 and fell 0.2 at epoch 20, so more epochs on the same schedule would probably add little. That is a judgement, not a measurement.

**Linking, for Phase 5.** End-to-end gain over no linker at all:

| Detector | Authors' linker | Words right | Perfect linking | Words right |
|---|---|---|---|---|
| MTSv3 | +0.82 | -15 | +0.72 | +33 |
| Small detector | +0.56 | -6 | +1.07 | +42 |
| DBNet++ | +0.74 | 0 | +1.34 | +54 |

The case for the cut holds: perfect linking is worth at most 1.34 points, and the authors' linker never makes more words right. But "the linker adds more than perfect linking would" is true only with MTSv3.

### Annotations

| Split | Volumes | Images | Regions | Links |
|---|---|---|---|---|
| train | 89 | 8,763 | 50,064 | 1,923 |
| val | 10 | 890 | 4,636 | 161 |
| test | 10 | 949 | 6,765 | 177 |
| total | 109 | 10,602 | 61,465 | 2,261 |

- The test split has 6,576 words once linked fragments are joined.
- Perfect regions and text with no links scores 95.93 end-to-end Hmean on test. So linking can add at most 4.07 points on top of perfect earlier stages.

Images against annotations (`scripts/check_images.py`):

- All 949 test images are present at their annotated size.
- The test and val labels in the zip equal the GitHub copy used here.
- The 2026 release resized one training volume, PrayerHaNemurenai (98 pages). The zip has rescaled labels for it, so **training must use the zip's labels for that volume**.
- 32 train and val pages are recorded as 0x0 in the annotations. None has a region.

Checks on the evaluation script:

- 36 unit tests pass. They also caught all 12 bugs planted in the scorer on purpose. That was a one-off check.

- Ground truth scored against itself gives 100 on every metric.
- Detection P/R/H equals the authors' `MTSv3/COO_eval` script to three decimals on three sets of synthetic jittered boxes over the test split. This was a one-off check and is not in the repo.
- Test links equal the authors' M4C link file on every page.

## Blocked

Nothing.

## Decisions needed

None.
