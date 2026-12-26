The COO authors' best released models for reading manga sound effects score 81 at detection and 78 at reading when tested alone, but only 60.0 when chained; with MTSv3, the detector their paper tests, the chain scores 49.4.

This repo measures that gap, and where it comes from. The benchmark is [COO](https://github.com/ku21fan/COO-Comic-Onomatopoeia) (Baek, Matsui and Aizawa, ECCV 2022). Its paper scores each stage using ground truth from the other stages. I found no published end-to-end number for it.

| Authors' released models, with MTSv3, 949 test pages | Published, alone | Measured here, alone | Measured here, chained |
|---|---|---|---|
| Detection Hmean | 68.0 | 67.98 | 67.98 |
| Recognition accuracy | 81.2 | 81.21 | 73.46 |
| Link Hmean | 70.2 | 69.23 | 13.02 |
| **End-to-end Hmean** | none found | | **49.44** |

The 81.21 uses the authors' test rule, which looks at the length of the true text. Without it the reader scores 77.99, and the chain runs without it. The 69.23 counts a repeated link once; with the authors' counting it is 70.76.

The published figures are from the leaderboard in the COO GitHub README, one released checkpoint each. The paper reports averages of three training runs, which differ. [STATUS.md](STATUS.md) gives the source and exact definition of each.

## Changing the detector

The authors' reader and linker stay the same. Brackets are 95% intervals.

| Detector | Detection Hmean | End-to-end Hmean | Words right, of 6,576 |
|---|---|---|---|
| MTSv3 | 67.98 | 49.44 [47.7, 51.1] | 3,130 |
| Small detector trained here, 11.5M parameters | 70.12 | 49.25 [47.4, 51.2] | 2,810 |
| DBNet++, from the authors' leaderboard | 80.64 | 60.05 [58.1, 61.9] | 3,665 |

The small detector beats MTSv3 by 2.1 points alone, but ties with it end to end and gets fewer words right. It is well behind DBNet++. The 80.64 is higher than the leaderboard's 72.9 for the same weights, because image size and thresholds were chosen on validation pages here.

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

To train the small detector and compare it with MTSv3 and DBNet++ (about 3 hours of training on an M3 Pro, plus about an hour of scoring):

```bash
uv venv --python 3.12 data/detector/.venv
uv pip install --python data/detector/.venv/bin/python -r detector/requirements.txt -e .
P=data/detector/.venv/bin/python
$P detector/train.py
$P detector/predict.py --split val --sweep          # thresholds are chosen on validation
$P detector/predict.py --split test                 # then test is run once
$P baseline/dbnetpp.py --split val --sample 5 --sweep
$P baseline/dbnetpp.py --split test
for name in small DBpp; do
  data/baseline/.venv/bin/python baseline/run.py read --regions $name
  data/baseline/.venv/bin/python baseline/run.py link --regions $name --texts read
done
.venv/bin/python scripts/score_detectors.py
```

The demo shell draws a predictions file over a page image. It contains no model.

```bash
npm --prefix web install
npm --prefix web run dev
```

## How scoring works

- **Detection:** a predicted region matches a ground-truth region when IoU is above 0.5, first fit in file order. This is the authors' own rule.
- **Recognition:** exact text match, over matched regions.
- **Link:** the predicted fragments must be the same fragments in the same order.
- **End to end:** a word is a link, or a region in no link. It counts only if every fragment matches, in order, and the joined text is exact. A model that finds a split word as one large region therefore gets no credit for it.

- **Word losses:** each wrong word is put down to the first stage that broke it: a fragment not detected, else a wrong reading, else a wrong link.

`--match iou` scores a chained system. `--match id` scores one stage alone with ground-truth regions, as the paper does.

## Licences

- The authors' code and weights are downloaded, not copied here. The MTSv3 code is CC BY-NC 4.0. The DBNet++ code has no licence file, so none of it is copied.
- COO annotations: CC BY 4.0. They are downloaded, not committed.
- Manga109 images: gated, no redistribution. They are never committed, and `.gitignore` excludes all image files.
- No sample page is included yet. One will be added with its source and terms.
