# Status

Phase 2, baseline: done. Nothing is blocked. Waiting for the go-ahead for Phase 3.

## Done

- Phase 0: repo scaffold, COO loader, demo shell, dataset facts confirmed.
- Phase 1: `sfxread-eval` command and hand-built unit tests for the metrics.
- Phase 2: the authors' released detector, reader and linker, run alone and chained on the 949 test pages, on an M3 Pro. Kaggle was not needed.
- Access: full Manga109 (2026 release) approved and downloaded on 2026-12-26. The zip's SHA-256 matches Hugging Face. It is not in git.

## Numbers

### Baseline: the authors' released models on the test split

From `scripts/score_baseline.py`, saved in `results/baseline.json`. "Alone" means the other stages are given as ground truth.

| Stage | Alone | Published | Chained |
|---|---|---|---|
| Detection Hmean | 67.98 | 68.0 | 67.98 |
| Recognition accuracy | 77.99, or 81.21 with the label hint | 81.2 | 73.46, on the 4,461 matched regions |
| Link Hmean | 69.23, or 70.76 with the authors' counting | 70.2 | 13.02 |
| **End-to-end Hmean** | | none found | **49.44** (P 51.43, R 47.60) |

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

- Whether Phase 5 (the linker) should stay as planned. With this detector and reader, even perfect links add only 0.72 points over no linker (48.62 to 49.34). It matters for link Hmean, but hardly at all for end to end.
