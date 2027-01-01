In a three-stage manga SFX pipeline, a fine-tuned reader adds 3.6 points end to end on volumes its base model never saw, while a linker that is 23 points better on its own adds 0.5, because only 177 links exist among 6,576 words.

**Demo:** [manga-sfx-reader.vercel.app](https://manga-sfx-reader.vercel.app), with two sample pages. [Results](https://manga-sfx-reader.vercel.app/results/).

Everything else here is evidence for that first sentence. Stage score and stage importance are different things, and importance depends on how often the stage fires.

| Change | Better alone by | Better end to end by |
|---|---|---|
| **Reader:** manga-ocr fine-tuned here, against the authors' reader, on the 4 test volumes manga-ocr never saw | 4.97 points of accuracy [3.64, 6.19], 80.17 to 85.14 | **3.61** [2.34, 4.83] |
| **Linker:** the authors' trained linker, against simple rules, on all 10 test volumes, end to end behind my reader | 22.7 points of link Hmean [15.4, 30.9], 48.00 to 70.73 | **0.50** [0.21, 0.83] |

**Why "never saw" matters.** manga-ocr was pretrained on manga that includes six of the ten test volumes, so a gain measured on all ten could be partly memory. On the four it never saw, the gain holds. On all ten it is larger, 4.48 end to end, so I lead with the clean number. [The full check](#had-the-reader-seen-the-test-volumes).

**What one more point of each stage adds, end to end:** detection **0.67** [0.62, 0.71], reading **0.76** [0.74, 0.78], linking **0.02** [0.01, 0.03].

The table and the slopes use DBNet++, the COO authors' best released detector. Brackets are 95% intervals, resampling pages. [Seven chains](#what-one-point-of-each-stage-is-worth-end-to-end) give the same picture.

This repo measures how errors compound across detection, reading and linking. The benchmark is [COO](https://github.com/ku21fan/COO-Comic-Onomatopoeia) (Baek, Matsui and Aizawa, ECCV 2022). Its paper scores each stage using ground truth from the other stages. I found no published end-to-end number for it.

## Results

All 949 test pages, with the authors' linker in every chain. Brackets are 95% intervals, resampling pages.

| Detector | Reader | Detection Hmean | Reading, on the regions found | **End-to-end Hmean** | Words right, of 6,576 | Against the baseline |
|---|---|---|---|---|---|---|
| **DBNet++ (baseline)** | **authors'** | 80.64 | 75.88 | **60.05** [58.12, 61.94] | 3,665 | |
| DBNet++ | manga-ocr, tuned here | 80.64 | 81.12 | **64.53** [62.64, 66.23] | 3,945 | **+4.48** [3.63, 5.40] |
| Mine, larger | manga-ocr, tuned here | 75.25 | 79.26 | **58.56** [56.70, 60.29] | 3,457 | **-1.49** [-2.68, -0.16] |
| Mine, larger | authors' | 75.25 | 73.73 | **54.36** [52.57, 56.23] | 3,203 | **-5.70** [-6.76, -4.62] |
| Mine, first | manga-ocr, tuned here | 70.12 | 77.90 | **53.57** [51.68, 55.34] | 3,061 | **-6.48** [-7.89, -5.01] |
| Mine, first | authors' | 70.12 | 71.96 | **49.25** [47.39, 51.18] | 2,810 | **-10.81** [-11.97, -9.53] |
| MTSv3 (the paper's detector) | authors' | 67.98 | 73.46 | **49.44** [47.68, 51.06] | 3,130 | **-10.61** [-12.11, -9.09] |

- **The baseline is the authors' strongest released chain.** Its stages score 80.64 at detection and 77.99 at reading alone, and 60.05 chained.
- **My detector loses to DBNet++,** by 5.39 points alone [4.42, 6.31] and 5.70 end to end [4.62, 6.76]. It misses more regions, above all tiny ones: under about 30 pixels across it finds 34%, against 45%. It had about 7 hours of training on a laptop, over two runs.
- **What more compute might buy:** a larger backbone and higher resolution are the likeliest ways to find the tiny regions. Neither was tried, so I can't say how far they would go. Matching DBNet++ would be worth about 6 points end to end, the measured gap between the two chains that use my reader.
- **My reader helps:** manga-ocr fine-tuned on COO reads 83.49% of the true regions, against 77.99% for the authors' reader. That adds 4.2 to 4.5 points end to end, about the same behind all three detectors it was tried with. Its training was cut from 8 passes to 4 for time, and validation was still improving at the end. Part of its test score may come from [volumes manga-ocr had already seen](#had-the-reader-seen-the-test-volumes).
- **With both of my models, the chain is still 1.49 points below the baseline** [0.16, 2.68]. With my rule-based linker as well, it is 1.90 below [0.59, 3.09].

## What one point of each stage is worth, end to end

| Chain | Detection | Reading | Linking |
|---|---|---|---|
| DBNet++ + authors' reader (baseline) | 0.67 [0.62, 0.71] | 0.76 [0.74, 0.78] | 0.02 [0.01, 0.03] |
| DBNet++ + tuned manga-ocr | 0.74 [0.70, 0.79] | 0.76 [0.74, 0.78] | 0.02 [0.01, 0.03] |
| Mine, larger + authors' reader | 0.71 [0.67, 0.75] | 0.71 [0.68, 0.73] | 0.03 [0.02, 0.05] |
| Mine, larger + tuned manga-ocr | 0.79 [0.76, 0.83] | 0.72 [0.70, 0.74] | 0.03 [0.01, 0.04] |
| Mine, first + authors' reader | 0.74 [0.70, 0.77] | 0.66 [0.64, 0.68] | 0.02 [0.01, 0.04] |
| Mine, first + tuned manga-ocr | 0.83 [0.79, 0.86] | 0.67 [0.64, 0.69] | 0.02 [0.01, 0.03] |
| MTSv3 + authors' reader | 0.71 [0.68, 0.74] | 0.64 [0.62, 0.66] | 0.00 [-0.02, 0.01] |

Detection and reading are worth about the same, because every word needs both. Few words need linking. The test fixes a random tenth of one stage's errors and measures the end-to-end gain.

Real model swaps agree for reading: the slope predicts +4.00 behind DBNet++ and the measured gain is +4.48. For detection the real gain is larger, about 1 point per point when I swap one DBNet-style detector for a better one, because a better detector also finds regions that are easier to read.

## Linking: a large gap alone, a small one end to end

I wrote a rule-based linker instead of training one, because perfect linking would add at most 1.40 points to any of these chains. The rules join two fragments if they are close, in reading order, similar in size, and the text fits: the second starts with a character that rarely starts a word, such as ッ or ン, or the joined text is a common word in the training labels.

| | Link Hmean alone, on true regions and texts | End-to-end Hmean, DBNet++ and my reader |
|---|---|---|
| No linker | | 63.57 |
| Rules | 48.00 | 64.03 |
| Authors' trained linker | 70.73 | 64.53 |
| Perfect linking | 100 | 64.97 |

**The trained linker is 22.7 points better alone and only 0.50 better end to end** [0.21, 0.83]. That is the thesis in one table. The rules do lose to it, in every chain.

Telling the rules which panel each fragment is in adds at most 0.03 points, even with Manga109's own annotated panels, so I did not add a panel detector.

## Had the reader seen the test volumes?

Partly. manga-ocr was trained on dialogue from Manga109-s, which contains 6 of the 10 test volumes. The other 4 are a clean test.

| Test regions | Count | Authors' reader | manga-ocr as released | manga-ocr, fine-tuned here | Gain |
|---|---|---|---|---|---|
| All | 6,765 | 77.99 | 30.85 | 83.49 | +5.50 [4.53, 6.45] |
| **4 volumes manga-ocr never saw** | 4,104 | 80.17 | 34.33 | **85.14** | **+4.97** [3.64, 6.19] |
| 6 volumes in its training data | 2,661 | 74.63 | 25.48 | 80.95 | +6.31 [4.74, 7.85] |
| of those, regions touching a text box it could have trained on | 312 | 67.31 | 43.27 | 80.13 | +12.82 [7.64, 17.71] |

- **The gain holds on the clean volumes,** and so does the gain end to end: +3.61 [2.34, 4.83] behind DBNet++ and +3.91 [2.80, 5.07] behind my detector.
- **It is a limitation all the same.** The gain is larger on the volumes it had seen, end to end +5.80 against +3.61 behind DBNet++, so the headline numbers may be flattered. The two groups also differ in age and style, and four volumes is a small test.

## Against the published numbers

| Authors' released models | Published, alone | Measured here, alone | Chained, DBNet++ | Chained, MTSv3 |
|---|---|---|---|---|
| Detection Hmean, DBNet++ | 72.9 | 80.64 | 80.64 | |
| Detection Hmean, MTSv3 | 68.0 | 67.98 | | 67.98 |
| Recognition accuracy | 81.2 | 81.21 | 75.88 | 73.46 |
| Link Hmean | 70.2 | 69.23 | 35.40 | 13.02 |
| **End-to-end Hmean** | none found | | **60.05** | **49.44** |

- The published figures are from the leaderboard in the COO GitHub README, one released checkpoint each. The paper reports averages of three training runs, which differ. [STATUS.md](STATUS.md) gives the source and exact definition of each.
- DBNet++ scores higher here than published, with the same weights, because image size and thresholds were chosen on validation pages.
- The 81.21 uses the authors' test rule, which looks at the length of the true text. Without it the reader scores 77.99, and the chains run without it.
- The 69.23 counts a repeated link once; with the authors' counting it is 70.76. The 70.73 in the linking section also drops links that reuse a fragment, as the chains do.

Full breakdown and current state: [STATUS.md](STATUS.md).

## Run it

```bash
uv sync --python 3.12
scripts/fetch_coo.sh                              # annotations only, pinned commit
.venv/bin/python scripts/check_dataset.py         # counts against the paper's Table 1
.venv/bin/python scripts/annotation_ceilings.py   # what a perfect answer scores
.venv/bin/python -m pytest
.venv/bin/sfxread-eval predictions.json --split test   # --help explains the file format
```

To reproduce the baseline you need approved Manga109 access, with the 2026 release zip in `data/manga109/`. The runs take about 40 minutes on an M3 Pro.

```bash
scripts/fetch_baseline.sh                         # the authors' code and weights, 3.2 GB
uv venv --python 3.11 data/baseline/.venv
uv pip install --python data/baseline/.venv/bin/python -r baseline/requirements.txt -e .
baseline/run_all.sh
.venv/bin/python scripts/score_baseline.py
```

To train the detectors and the reader and score every chain (about 9 hours of training on an M3 Pro, plus about 3 hours of scoring):

```bash
scripts/fetch_reader.sh                             # the released manga-ocr weights, 444 MB
uv venv --python 3.12 data/detector/.venv
uv pip install --python data/detector/.venv/bin/python -r detector/requirements.txt -r reader/requirements.txt -e .
P=data/detector/.venv/bin/python
$P detector/train.py small
$P detector/predict.py small --split val --sweep    # settings are chosen on validation
$P detector/predict.py small --split test           # then test is run once
$P detector/train.py medium
$P detector/predict.py medium --split val --sweep --zooms 1 1.25 1.5 1.75 2
$P detector/predict.py medium --split test
$P baseline/dbnetpp.py --split val --sample 5 --sweep
$P baseline/dbnetpp.py --split test
$P reader/train.py
$P reader/predict.py --regions truth DBpp medium small
$P reader/predict.py --regions truth --model original
for name in small medium DBpp; do
  data/baseline/.venv/bin/python baseline/run.py read --regions $name
  data/baseline/.venv/bin/python baseline/run.py link --regions $name --texts read
  data/baseline/.venv/bin/python baseline/run.py link --regions $name --texts mocr
done
.venv/bin/python scripts/score_chains.py
.venv/bin/python scripts/sensitivity.py
.venv/bin/python scripts/check_contamination.py     # the reader on volumes manga-ocr never saw
```

To tune the linking rules on validation and score them (about 10 minutes):

```bash
$P detector/predict.py medium --split val
$P reader/predict.py --split val --regions medium
.venv/bin/python linker/tune.py
.venv/bin/python scripts/score_linkers.py
```

## The error analysis in short

- **Most lost words were never found.** Of the baseline's 2,911 wrong words, 1,668 were lost at detection, 1,189 misread and 54 joined wrongly. With all my models it is 2,164, 913 and 47.
- **My detector misses small lettering.** Under 30 pixels it finds 34% of regions, against DBNet++'s 45%.
- **It also drops 10 regions by accident** on the test pages, 6 of them correct. Growing a region's outline sometimes leaves a stray sliver, and my code then throws both pieces away. Fixing it would move detection from 75.25 to 75.29. The browser version kept one such region and gave the bug away. I left it in, so every number here comes from the same detector.
- **On an unfamiliar page, the detector fails and the reader does not.** All my models together read 0 of the 4 words on a page drawn in a style from no training data. The baseline reads 2. Given the true regions, though, my reader gets 5 of 5 pieces right, the authors' reader 5 of 5, and manga-ocr before fine-tuning 3 of 5. My detector had scored two of the words just under its threshold. One page is too few to measure robustness, but it gives no sign that fine-tuning cost the reader any.

| Time per page, median of 12 free pages | Detect | Read | Join | Whole page |
|---|---|---|---|---|
| My chain, Python | 0.15 s | 0.22 s | under 0.01 s | **0.37 s** (0.36 to 0.40) |
| My chain, in the browser | 0.69 s | 1.53 s | under 0.01 s | **2.23 s** (1.39 to 4.55) |
| Baseline, Python | 0.96 s | 0.20 s | 0.68 s | **1.84 s** (1.78 to 2.05) |

M3 Pro MacBook on battery, one system at a time, after a warm-up. The browser also reads the regions below the confidence threshold, 92 instead of 74, so that the slider can work. It is not a fair race: the authors' detector had to run on the processor, because the library version their code needs can't run it on Apple's graphics chip.

## The web app

A static site with two sample pages. Uploads work only in a copy you build with your own weights, because mine were trained on Manga109 and are not published. There, every model runs in the browser, and an uploaded page never leaves it.

- **Trace.** Click a word to see the region the detector found and its score, what the reader was given and how sure it was of each character, and why the pieces were joined or left apart.
- **Sliders.** Detection confidence and overlap, with the region and word counts changing as they move. The joining rules rerun each time, on the public site too.
- **Before and after fine-tuning.** Each page is read twice, by manga-ocr as released and by the fine-tuned reader, on the same regions.
- **The authors' models** appear on the two sample pages only, as results computed beforehand. They can't be shipped: DBNet++'s repository has no licence, the MTSv3 code is non-commercial, and the linker needs a 2.4 GB word-vector file.
- **Corrections** are kept in the visitor's browser and can be downloaded.

The readers are stored with 8-bit weights, 119 MB each instead of 460. On 371 validation regions the fine-tuned one is right 321 times before and after, and the released one 122 and 123. On 12 more pages of the sample volume the browser found the same 73 regions as the Python code and read all 73 the same, plus one region that Python drops through the bug above.

```bash
uv pip install --python $P onnx==1.24.0 onnxruntime==1.32.0 onnxscript==0.7.2
$P web/export/export.py                       # the models, for the browser
npm --prefix web install
npm --prefix web run build && npm --prefix web start   # http://localhost:3000, with uploads on
```

To remake the saved results and the numbers on the results page:

```bash
data/baseline/.venv/bin/python baseline/serve.py &     # the authors' chain, on this machine only
$P web/export/samples.py                               # the two sample pages
.venv/bin/python scripts/error_analysis.py
$P detector/dropped.py medium
$P scripts/unfamiliar.py && data/baseline/.venv/bin/python scripts/unfamiliar.py --authors
$P scripts/latency.py mine PAGES && data/baseline/.venv/bin/python scripts/latency.py baseline PAGES
.venv/bin/python scripts/make_results.py               # collects everything into web/app/results/data.json
```

### The sample pages

| | Unfamiliar lettering | Manga page |
|---|---|---|
| What | Four katakana sound effects drawn for this project | 『ブラックジャックによろしく』 佐藤秀峰, *Give My Regards to Black Jack*, SHUHO SATO, volume 1, page 39 of the PDF, unchanged |
| Source | `web/export/draw_sample.py` | [densho810.com/free](https://densho810.com/free/), the publisher's own page, file `001bj.zip` |
| Licence | Made for this project, so no one else's rights are involved | The publisher's terms of use on that page, last revised 2017-08-31: free to copy, publish and adapt, commercially or not, if the title and author are shown |
| Retrieved | Made 2026-12-28 | 2026-12-28 |

The "Unfamiliar lettering" page is drawn by code, stroke by stroke, with no font. It is not pen on paper. Neither page is from Manga109, and no Manga109 image is in this repository or on the site.

## How scoring works

- **Detection:** a predicted region matches a ground-truth region when IoU is above 0.5, first fit in file order. This is the authors' own rule.
- **Recognition:** exact text match, over matched regions.
- **Link:** the predicted fragments must be the same fragments in the same order.
- **End to end:** a word is a link, or a region in no link. It counts only if every fragment matches, in order, and the joined text is exact. A model that finds a split word as one large region therefore gets no credit for it.

- **Word losses:** each wrong word is put down to the first stage that broke it: a fragment not detected, else a wrong reading, else a wrong link.

`--match iou` scores a chained system. `--match id` scores one stage alone with ground-truth regions, as the paper does.

## Licences

- The authors' code and weights are downloaded, not copied here. The MTSv3 code is CC BY-NC 4.0. The DBNet++ code has no licence file, so none of it is copied.
- The reader starts from [manga-ocr](https://huggingface.co/kha-white/manga-ocr-base), Apache-2.0. It was pretrained partly on dialogue from Manga109-s, which includes 6 of the 10 test volumes; see above for what that changes.
- COO annotations: CC BY 4.0. They are downloaded, not committed.
- Manga109 images: gated, no redistribution. They are never committed, and `.gitignore` excludes all image files.
- The two sample pages are free to share. [Their sources and terms](#the-sample-pages). No Manga109 page is included.
- `web/app/words.json` counts the words in COO's training labels, CC BY 4.0.
