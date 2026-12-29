# Status

Phase 7, results and write-up: built and measured. The site is not online yet: it needs a Vercel login, which only the account's owner can do. It will show the two sample pages, with uploads off until Manga109 agrees to the weights being published.

**The thesis:** stage score and stage importance are different things, and importance depends on how often the stage fires. The lowest-scoring stage, linking, is nearly irrelevant, because only 177 links exist among 6,576 words.

## The baseline is DBNet++ at 60.05 end to end

**Phase 2 got this wrong.** It reported 49.44, from the authors' MTSv3 detector. Their strongest released detector is DBNet++, and the same chain with it scores **60.05** (95% interval 58.1 to 61.9).

**Why it was missed:** the README leaderboard lists DBNet++ above MTSv3, with a download link. Phase 2 used MTSv3 because it is the detector the paper tests, and assumed the DBNet++ weights could not be downloaded without trying the link. The link works. Phase 2 also did not say that a stronger detector was on the leaderboard, which it should have. Every comparison now starts from DBNet++. MTSv3 stays in the tables as the paper's detector.

## Results

All 949 test pages, with the authors' linker in every chain. Brackets are 95% intervals from resampling pages. They do not cover the luck of a training run: each model here was trained once. From `scripts/score_chains.py`, saved in `results/chains.json`.

| Detector | Reader | Detection Hmean | Reading, on the regions found | **End-to-end Hmean** | Words right, of 6,576 | Against the baseline |
|---|---|---|---|---|---|---|
| **DBNet++ (baseline)** | **authors'** | 80.64 | 75.88 | **60.05** [58.12, 61.94] | 3,665 | |
| DBNet++ | manga-ocr, tuned here | 80.64 | 81.12 | **64.53** [62.64, 66.23] | 3,945 | **+4.48** [3.63, 5.40] |
| Mine, larger | manga-ocr, tuned here | 75.25 | 79.26 | **58.56** [56.70, 60.29] | 3,457 | **-1.49** [-2.68, -0.16] |
| Mine, larger | authors' | 75.25 | 73.73 | **54.36** [52.57, 56.23] | 3,203 | **-5.70** [-6.76, -4.62] |
| Mine, first | manga-ocr, tuned here | 70.12 | 77.90 | **53.57** [51.68, 55.34] | 3,061 | **-6.48** [-7.89, -5.01] |
| Mine, first | authors' | 70.12 | 71.96 | **49.25** [47.39, 51.18] | 2,810 | **-10.81** [-11.97, -9.53] |
| MTSv3 (the paper's detector) | authors' | 67.98 | 73.46 | **49.44** [47.68, 51.06] | 3,130 | **-10.61** [-12.11, -9.09] |

**My detector loses to DBNet++, by 5.39 points alone [4.42, 6.31] and 5.70 end to end [4.62, 6.76] with the authors' reader.** With both of my models the chain is still 1.49 points below the authors' released baseline. The only chain that beats the baseline uses their detector and my reader.

- **Why it loses:** it misses more regions, 2,204 of 6,765 against 1,706. The largest gap is on tiny ones: under about 30 pixels across it finds 34%, against 45% for DBNet++. It also does worse on very large ones, over about 200 pixels: 67% against 75%.
- **What more compute would change (a judgement, not a measurement):** the validation score was still rising when the time ran out (71.6, 71.9, 72.3 at epochs 12, 15 and 18, on a third of the pages), but only slowly, so more epochs alone would probably not close a 5-point gap. A ResNet-50 backbone, which takes 1.8 times as long per step on this laptop, and training at higher resolution for the tiny regions are the more likely gains. Neither was tried, so how far they would go is unknown. Matching DBNet++ would be worth about 6 points end to end: with the tuned reader the measured gap is 5.97 [4.85, 7.07].

### What one point of each stage is worth, end to end

| Chain | Detection | Reading | Linking |
|---|---|---|---|
| DBNet++ + authors' reader (baseline) | 0.67 [0.62, 0.71] | 0.76 [0.74, 0.78] | 0.02 [0.01, 0.03] |
| DBNet++ + tuned manga-ocr | 0.74 [0.70, 0.79] | 0.76 [0.74, 0.78] | 0.02 [0.01, 0.03] |
| Mine, larger + authors' reader | 0.71 [0.67, 0.75] | 0.71 [0.68, 0.73] | 0.03 [0.02, 0.05] |
| Mine, larger + tuned manga-ocr | 0.79 [0.76, 0.83] | 0.72 [0.70, 0.74] | 0.03 [0.01, 0.04] |
| Mine, first + authors' reader | 0.74 [0.70, 0.77] | 0.66 [0.64, 0.68] | 0.02 [0.01, 0.04] |
| Mine, first + tuned manga-ocr | 0.83 [0.79, 0.86] | 0.67 [0.64, 0.69] | 0.02 [0.01, 0.03] |
| MTSv3 + authors' reader | 0.71 [0.68, 0.74] | 0.64 [0.62, 0.66] | 0.00 [-0.02, 0.01] |

From `scripts/sensitivity.py`, saved in `results/sensitivity.json`. A random tenth of one stage's errors on the test pages is fixed, and the end-to-end gain is divided by that stage's own gain. Averaged over 20 draws. The linker is not rerun.

**Fixing one stage completely** would add this many points end to end:

| Chain | Detection | Reading | Linking |
|---|---|---|---|
| DBNet++ + authors' reader (baseline) | +12.98 | +18.34 | +0.60 |
| DBNet++ + tuned manga-ocr | +14.32 | +14.41 | +0.44 |
| Mine, larger + tuned manga-ocr | +19.23 | +15.01 | +0.41 |

What this says:

- **The weakest stage is not the one that matters.** Linking scores lowest by far (13 to 42 Hmean), and a point of it is worth about 0.02. Only 177 links exist among 6,576 words, so most words never reach that stage.
- **Detection and reading are worth about the same,** 0.64 to 0.83 per point. A word needs both, so improving one makes each point of the other worth more: with the better reader, a detection point rises from 0.67 to 0.74 behind DBNet++.
- **So the planned headline, "accuracy is governed by where the weakest stage sits", does not hold.** What counts is how many words pass through a stage. Between detection and reading, the one with more errors left has more to give.

**Checked against real model swaps.** The prediction is the change in a stage's score times its slope:

| Swap | Stage change | Predicted | Measured |
|---|---|---|---|
| Better reader behind DBNet++ | reading +5.24 | +4.00 | +4.48 |
| Better reader behind mine, larger | reading +5.53 | +3.90 | +4.21 |
| Better reader behind mine, first | reading +5.94 | +3.93 | +4.32 |
| Mine, first to mine, larger (authors' reader) | detection +5.13 | +3.80 | +5.11 |
| Mine, larger to DBNet++ (authors' reader) | detection +5.39 | +3.84 | +5.70 |

- **A better reader is worth the same at every detection quality tried:** +4.48 [3.63, 5.40], +4.21 [3.33, 5.10] and +4.32 [3.42, 5.23].
- **A real detection point is worth about 1.0, not 0.7,** in these DBNet-style swaps, because a better detector also gives the reader easier regions. Adding the reading change that came with it predicts +4.97 and +5.36.
- **Hmean can hide this.** MTSv3 has the lowest detection Hmean but finds more regions than my first detector, and ties with it end to end.

### Linking: rules, the trained linker, and perfect linking

From `scripts/score_linkers.py`, saved in `results/linkers.json`. End-to-end gain over no linker at all:

| Detector | Reader | No linker | Rules | Authors' linker | Perfect linking |
|---|---|---|---|---|---|
| DBNet++ | authors' | 59.31 | +0.39 [0.13, 0.68] | +0.74 [0.41, 1.08] | +1.34 |
| DBNet++ | tuned manga-ocr | 63.57 | +0.46 [0.17, 0.78] | +0.96 [0.63, 1.34] | **+1.40** |
| Mine, larger | authors' | 53.87 | +0.19 [-0.06, 0.46] | +0.49 [0.19, 0.84] | +0.98 |
| Mine, larger | tuned manga-ocr | 57.87 | +0.28 [0.03, 0.55] | +0.69 [0.38, 1.05] | +1.10 |
| Mine, first | authors' | 48.69 | +0.27 [0.01, 0.55] | +0.56 [0.22, 0.90] | +1.07 |
| Mine, first | tuned manga-ocr | 52.73 | +0.33 [0.05, 0.61] | +0.84 [0.51, 1.23] | +1.17 |
| MTSv3 | authors' | 48.62 | +0.32 [0.06, 0.55] | +0.82 [0.55, 1.07] | +0.72 |

- **Why no linker was trained:** perfect linking adds at most 1.40 points to any chain here. The authors' trained linker already gets 0.96 of that.
- **Score against importance:** on true regions and texts the authors' linker scores 70.73 link Hmean and the rules 48.00, a gap of 22.7 points. End to end, behind DBNet++ and the tuned reader, the gap is 0.50 [0.21, 0.83].
- **The rules are not competitive.** They trail the authors' linker by 0.29 to 0.51 points in every chain. In five of the seven chains the 95% interval excludes zero.
- **Most of what any linker gains is fewer wrong words, not more right ones.** Behind DBNet++ and the tuned reader the rules get 4 more words right, the authors' linker 17 and perfect linking 56.
- **With all three of my stages** (larger detector, tuned reader, rules) the chain scores 58.15, below the baseline by 1.90 [0.59, 3.09].
- **Panels do not help.** Requiring both fragments to share a panel adds at most 0.03 points, even with Manga109's own annotated panels. A real panel detector could not do better by much, so none was added.

The rules, in `linker/rules.py`: the gap is at most 2 times the size of the larger fragment, the second lies right of or below the first, one is at most twice the area of the other, and the text fits. The text fits if the second fragment starts with a character that rarely starts a word (ッ, ン, ー and similar), or if the joined text occurs at least 5 times as a word in the training labels. A first fragment that is itself a word more than 5 times as common as the joined text is left alone. The word counts come from the training labels. Settings were chosen on validation behind my detector and reader, and test was run once. The link Hmean alone uses its own validation-chosen settings.

The 70.73 drops invalid links, as the chains do. Without that the authors' linker scores 69.23.

### Had the reader seen the test volumes?

**Partly, and the gain holds without them.** From `scripts/check_contamination.py`, saved in `results/contamination.json`.

- **What manga-ocr trained on:** its [training code](https://github.com/kha-white/manga-ocr/blob/master/manga_ocr_dev/data/process_manga109s.py) reads the text boxes of the 2021-02-28 release of Manga109-s, 90% of them picked at random, plus synthetic text.
- **Which volumes:** the [dataset's site](https://manga109.github.io/manga109-project-website/en/explore.html) flags the 87 Manga109-s volumes. Six test volumes are among them (LoveHina 14, SaladDays 18, ParaisoRoad, MAD_STONE, MukoukizuNoChonbo, SyabondamaKieta). Four are not (MoeruOnisan 19, HighschoolKimengumi 20, ShimatteIkouze 26, TotteokiNoABC). This is the site's list as of 2026-12-28, assumed to match the 2021 release, which also had 87 volumes.
- So the fallback, scoring the newest volumes, was not needed.

| Test regions | Count | Authors' reader | manga-ocr as released | manga-ocr, fine-tuned here | Gain |
|---|---|---|---|---|---|
| All | 6,765 | 77.99 | 30.85 | 83.49 | +5.50 [4.53, 6.45] |
| **4 volumes manga-ocr never saw** | 4,104 | 80.17 | 34.33 | **85.14** | **+4.97** [3.64, 6.19] |
| 6 volumes in its training data | 2,661 | 74.63 | 25.48 | 80.95 | +6.31 [4.74, 7.85] |
| of those, regions touching a text box it could have trained on | 312 | 67.31 | 43.27 | 80.13 | +12.82 [7.64, 17.71] |

- **It holds end to end on the clean volumes:** +3.61 [2.34, 4.83] behind DBNet++, and +3.91 [2.80, 5.07] behind my larger detector.
- **Limitation:** the gain is larger on the seen volumes, end to end +5.80 [4.35, 7.28] and +4.66 [3.29, 6.09]. Some of the overall gain may therefore be memory. The groups also differ in age and style, so this is not proof either way, and four volumes is a small test. Two of the four show no clear gain on their own: ShimatteIkouze +1.48 [-2.56, 5.69] and TotteokiNoABC +3.15 [0.00, 6.33].
- **Correction:** an earlier version of this file said manga-ocr's training data did not include sound-effect labels. Some sound effects also carry a Manga109 text box, so it could have trained on some of these drawings directly. They are the 312 regions in the last row.

### The reader alone

All 6,765 true test regions, whole text exactly right:

| Reader | Accuracy | Texts that occur in training (5,338) | Texts that do not (1,427) |
|---|---|---|---|
| Authors' TRBA+2D | 77.99 [76.51, 79.46] | 85.44 | 50.11 |
| Authors' TRBA+2D, told whether the true text is long | 81.21 [79.85, 82.63] | 88.44 | 54.17 |
| manga-ocr as released | 30.85 [28.66, 32.91] | 35.72 | 12.61 |
| **manga-ocr, fine-tuned here** | **83.49** [82.13, 84.78] | 90.03 | 59.00 |

- The gain over the authors' reader is 5.50 points, 95% [4.53, 6.45]. The chains use neither reader with the length hint.
- Trained for 4 epochs, 2.4 hours on an M3 Pro. 8 were planned, but would have taken about 5 hours. Validation was still rising (72.6, 79.9, 84.4, 86.6), so this is probably not its limit.
- manga-ocr had seen 6 of the 10 test volumes. The section above measures what that changes.
- Weights: `kha-white/manga-ocr-base`, Apache-2.0, pinned in `scripts/fetch_reader.sh`.

### The extra detector run

Limited to four hours, and used 3.9. ResNet-34 instead of ResNet-18 (21.6M parameters), started from the first detector's weights, so about 6.8 hours of training in all. 18 epochs, pages enlarged up to 2.4 times in training, stronger augmentation.

- Validation Hmean rose from 71.58 to 76.63 on the same 890 pages. Test, run once: **75.25** (P 85.14, R 67.42), against 70.12 for the first run, a gain of 5.13 [4.27, 6.05].
- End to end it gains 5.11 [4.11, 6.13] with the authors' reader. It closes about half the gap to DBNet++.
- Page size 1.5 and the thresholds were chosen on validation, from sizes 1 to 2. The gain depends on enlarging the pages: at their original size the larger model scores 71.75 on validation, no better than the first.

## Changes to the plan

2026-12-29:

- **The site is static.** The local baseline server is only used to make the saved results for the two sample pages. Corrections now stay in the visitor's browser instead of a file.
- **The unfamiliar page does not show that fine-tuning cost robustness.** The proposed wording was that my reader got 0 of 4 words against the baseline's 2. The 0 is my whole chain. Given the true regions, my reader gets 5 of 5 pieces right, the authors' 5 of 5, and manga-ocr as released 3 of 5. The detector lost the words. From `scripts/unfamiliar.py`, saved in `results/unfamiliar.json`.
- **Latency is measured,** one system at a time on 12 free pages: 0.37 s per page for my chain in Python, 2.23 s in the browser, 1.84 s for the baseline with its detector on the processor. From `scripts/latency.py` and the site itself, saved in `results/latency.json`.

2026-12-28:

- **The README leads with the clean number.** The first line says 3.6 points end to end, not "about 5": 4.97 is the reader's gain in accuracy on its own, and 3.61 is what reaches the end of the chain, both on the four volumes manga-ocr never saw.
- **The unfamiliar page is drawn by code, not by a person with a pen.** A page drawn on paper can be uploaded in the app.

2026-12-27:

- **The baseline is DBNet++, not MTSv3.** See above.
- **One more detector run, limited to four hours of training,** then move on whatever the result.
- **Phase 4 is scored alone and behind two detectors,** to see what a better reader is worth at two detection qualities.
- **The contribution is the sensitivity table:** how much end-to-end accuracy one point of each stage is worth.
- **This repo's detector stays in every table, including where it loses.**

2026-12-26:

- **Phase 5 is cut down to a rule-based linker. No learned linker will be built.** This follows from a Phase 2 finding. With the baseline detector and reader, perfect linking would add only 0.72 points end to end (48.62 to 49.34). The authors' learned linker adds 0.82, but gets 15 fewer words right: it gains by merging false detections, not by linking. Phase 3 checked this behind two more detectors, see the linker table under Results.
- **Every published number now carries its source and definition.** See the table below.
- **The end-to-end number always carries its 95% interval.**
- **No latency is reported yet.** The Phase 2 runs shared a GPU. It will be measured again, with nothing else running, in a later phase.

## Done

- Phase 0: repo scaffold, COO loader, demo shell, dataset facts confirmed.
- Phase 1: `sfxread-eval` command and hand-built unit tests for the metrics.
- Phase 2: the authors' released detector, reader and linker, run alone and chained on the 949 test pages, on an M3 Pro. Kaggle was not needed.
- Phase 3: a small detector trained on the 8,763 training pages, compared alone and chained with MTSv3 and DBNet++.
- Phase 4: a larger detector, manga-ocr fine-tuned on the COO text, both readers chained behind the detectors, and the sensitivity table.
- Phase 5: a rule-based linker, compared with the authors' trained one and with perfect linking, and a check of what manga-ocr had seen before.
- Phase 6: a Next.js app with upload, a baseline or mine toggle that colours the differences, and an edit box per region that logs corrections. My models run in the browser as ONNX. The baseline runs on a local server, for licence and size reasons given in the README. Two sample pages, neither from Manga109.
- Phase 7: a results page filled in by `scripts/make_results.py`, the error analysis, latency, and a static site with a trace of each word, live thresholds, and manga-ocr before and after fine-tuning on the visitor's own page.
- Access: full Manga109 (2026 release) approved and downloaded on 2026-12-26. The zip's SHA-256 matches Hugging Face. It is not in git.

## Numbers

### Phase 2 in detail: the chain with MTSv3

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

MTSv3 ran with the authors' own settings, while DBNet++ had its size and thresholds chosen on validation here, so part of the gap between them may be tuning.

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

### Phase 3 in detail: the first detector

These are the Phase 3 findings, with the authors' reader and linker. The scores are in the results table above.

- **The first detector beats MTSv3 by 2.14 points alone and ties with it in the chain.** Alone the gain is 95% [0.53, 3.79]. End to end the difference is -0.19, 95% [-1.66, 1.27].
- **It gets 320 fewer words right than MTSv3.** Its Hmean holds up only because it also outputs 930 fewer wrong words (2,026 against 2,956). It finds fewer true regions (4,122 against 4,461) and the reader does slightly worse on them.
- **Tuning:** my detectors and DBNet++ had thresholds chosen on validation. MTSv3 ran at the authors' own 0.4. Raising that threshold only lowers its score (67.80 at 0.45, 66.91 at 0.5). Lower values were not tried.

The first detector (`small` in the code):

- DBNet-style, ImageNet ResNet-18 backbone, 11.5M parameters, written here.
- 20 epochs at batch 8 on 640-pixel crops, 2.9 hours on an M3 Pro. No paid GPU, and the budget did not run out.
- Images and labels both come from the zip, so PrayerHaNemurenai (98 pages) uses its rescaled labels.
- Weights are from epoch 18, the best on a third of the validation pages. Thresholds were chosen on all 890 validation pages (Hmean 71.58 there). Test was run once.
- On those validation pages the score rose only 1.2 points from epoch 16 to 18 and fell 0.2 at epoch 20, so more epochs on the same schedule would probably add little. That is a judgement, not a measurement.

**Linking.** The numbers are in the linker table under Results. Two earlier statements were too broad. "The linker adds more than perfect linking would" is true only with MTSv3. "It never makes more words right" is true only with the authors' reader: with the better reader it makes up to 17 more right.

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

- 43 unit tests pass: 36 for the scorer, 7 for the linking rules. The scorer's also caught all 12 bugs planted in it on purpose. That was a one-off check.

- Ground truth scored against itself gives 100 on every metric.
- Detection P/R/H equals the authors' `MTSv3/COO_eval` script to three decimals on three sets of synthetic jittered boxes over the test split. This was a one-off check and is not in the repo.
- Test links equal the authors' M4C link file on every page.

## Blocked

Nothing. One known bug is left in: the detector drops a region when growing its outline leaves a stray sliver. It costs 10 regions on test, 75.25 against 75.29 if fixed. See the README.

## Decisions needed

- **When to ask Manga109 about the weights** (support_comic@hal.t.u-tokyo.ac.jp). Uploads on the public site need my detector and fine-tuned reader in public. Manga109-s's terms allow publishing trained models if the dataset is named. The terms of the full Manga109, which I trained on, do not mention models, and 15 of the 89 training volumes are only in the full set. Until they agree, uploads stay off.
