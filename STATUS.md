# Status

Phase 1, repo and evaluation harness: done. Nothing is blocked. Waiting for the go-ahead for Phase 2.

## Done

- Phase 0: repo scaffold, COO loader, demo shell, dataset facts confirmed.
- Phase 1: `sfxread-eval` command and hand-built unit tests for the metrics.
- Access: full Manga109 (2026 release) approved and downloaded on 2026-12-26. The zip's SHA-256 matches Hugging Face. It is not in git.

## Numbers

No model has been run. These come from the annotations.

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

- Where Phase 2 may run. The authors' code is written for NVIDIA GPUs, which this Mac does not have. Plan: try it here first, and fall back to a private Kaggle notebook that downloads the images straight from Hugging Face.
