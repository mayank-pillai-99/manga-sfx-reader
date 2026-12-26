No end-to-end result yet: this repo will measure how much accuracy a manga sound-effect reader loses when detection, reading and linking are chained instead of scored separately.

The benchmark is [COO](https://github.com/ku21fan/COO-Comic-Onomatopoeia) (Baek, Matsui and Aizawa, ECCV 2022). Its paper scores each stage using ground truth from the other stages. I found no published end-to-end number for it.

Current state: see [STATUS.md](STATUS.md). No model has been trained or run.

## Run it

```bash
uv sync --python 3.12
scripts/fetch_coo.sh                              # annotations only, pinned commit
.venv/bin/python scripts/check_dataset.py         # counts against the paper's Table 1
.venv/bin/python scripts/annotation_ceilings.py   # what a perfect answer scores
.venv/bin/python -m pytest
.venv/bin/sfxread-eval predictions.json --split test   # --help explains the file format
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

- COO annotations: CC BY 4.0. They are downloaded, not committed.
- Manga109 images: gated, no redistribution. They are never committed, and `.gitignore` excludes all image files.
- No sample page is included yet. One will be added with its source and terms.
