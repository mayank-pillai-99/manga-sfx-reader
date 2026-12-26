"""Run the trained detector over a split and save its regions in the format baseline/run.py reads.

    python detector/predict.py --split val --sweep     # choose the thresholds on validation
    python detector/predict.py --split test            # then run test once, with those thresholds
"""

import argparse
import itertools
import json
import math

import numpy as np
import torch

from data import DATA, Pages
from dbnet import MEAN, STD, DBNet, device, regions
from sfxread.coo import Page, Region
from sfxread.evaluate import match_by_iou, prh

OUT = DATA / "baseline" / "out"
SETTINGS = DATA / "detector" / "settings.json"


@torch.no_grad()
def probabilities(model, pages, dev):
    """The region map of each page at its own size, padded to a multiple of 32 for the network."""
    for page in pages.pages:
        image = pages.image(page)
        h, w = image.shape[:2]
        x = np.zeros((math.ceil(h / 32) * 32, math.ceil(w / 32) * 32, 3), np.float32)
        x[:h, :w] = (image / np.float32(255) - np.float32(MEAN)) / np.float32(STD)
        prob = model(torch.from_numpy(x.transpose(2, 0, 1))[None].to(dev)).sigmoid()[0, 0, :h, :w].float().cpu().numpy()
        yield page, prob, (w, h)


def detect(model, pages, dev, **settings):
    return {page.key: regions(prob, size, **settings) for page, prob, size in probabilities(model, pages, dev)}


def score(pages, found, min_score=0.0):
    correct = predicted = 0
    for page in pages.pages:
        kept = [Region(str(i), p, "") for i, (p, s) in enumerate(found[page.key]) if s >= min_score]
        correct += len(match_by_iou(page.regions, kept))
        predicted += len(kept)
    return prh(correct, predicted, sum(len(p.regions) for p in pages.pages))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()
    if args.sweep and args.split != "val":
        raise SystemExit("error: thresholds are chosen on validation only")
    dev, pages = device(), Pages(args.split)
    model = DBNet(pretrained=False)
    model.load_state_dict(torch.load(DATA / "detector" / "best.pt", map_location="cpu", weights_only=True))
    model.to(dev).eval()

    if args.sweep:
        grid = {(cut, grow): {} for cut, grow in itertools.product((0.2, 0.3, 0.4), (1.5, 1.75, 2.0, 2.3))}
        for page, prob, size in probabilities(model, pages, dev):
            for (cut, grow), found in grid.items():
                found[page.key] = regions(prob, size, cut=cut, min_score=0.3, grow=grow)
        rows = [({"cut": cut, "grow": grow, "min_score": round(float(m), 2)}, score(pages, found, m))
                for (cut, grow), found in grid.items() for m in np.arange(0.3, 0.86, 0.05)]
        rows.sort(key=lambda r: -r[1]["H"])
        for settings, result in rows[:5]:
            print(settings, {k: round(v, 2) for k, v in result.items()})
        SETTINGS.write_text(json.dumps({"settings": rows[0][0], "val": rows[0][1]}, indent=2))
        return

    found = detect(model, pages, dev, **json.loads(SETTINGS.read_text())["settings"])
    data = {k: [{"id": str(i), "polygon": p, "score": s} for i, (p, s) in enumerate(v)] for k, v in found.items()}
    (OUT / f"{args.split}_small.json").write_text(json.dumps({"device": str(dev), "pages": data}))
    print(args.split, {k: round(v, 2) for k, v in score(pages, found).items()})


if __name__ == "__main__":
    main()
