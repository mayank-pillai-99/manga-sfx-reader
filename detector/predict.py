"""Run the trained detector over a split and save its regions in the format baseline/run.py reads.

    python detector/predict.py small --split val --sweep     # choose the thresholds on validation
    python detector/predict.py small --split test            # then run test once, with those thresholds
"""

import argparse
import itertools
import json
import math

import cv2
import numpy as np
import torch

from data import DATA, Pages
from dbnet import MEAN, STD, DBNet, device, regions
from sfxread.coo import Page, Region
from sfxread.evaluate import match_by_iou, prh

OUT = DATA / "baseline" / "out"
RUNS = {"small": (18, 1.0), "medium": (34, 1.5)}  # name: (ResNet depth, how much pages are enlarged while training)


@torch.no_grad()
def probabilities(model, pages, dev, zoom=1.0):
    """The region map of each page, enlarged by `zoom` and padded to a multiple of 32 for the network."""
    for page in pages.pages:
        image = pages.image(page)
        size = image.shape[1::-1]
        if zoom != 1:
            image = cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR if zoom > 1 else cv2.INTER_AREA)
        h, w = image.shape[:2]
        x = np.zeros((math.ceil(h / 32) * 32, math.ceil(w / 32) * 32, 3), np.float32)
        x[:h, :w] = (image / np.float32(255) - np.float32(MEAN)) / np.float32(STD)
        prob = model(torch.from_numpy(x.transpose(2, 0, 1))[None].to(dev)).sigmoid()[0, 0, :h, :w].float().cpu().numpy()
        yield page, prob, size


def detect(model, pages, dev, zoom=1.0, **settings):
    return {page.key: regions(prob, size, **settings) for page, prob, size in probabilities(model, pages, dev, zoom)}


def score(pages, found, min_score=0.0):
    correct = predicted = 0
    for page in pages.pages:
        kept = [Region(str(i), p, "") for i, (p, s) in enumerate(found[page.key]) if s >= min_score]
        correct += len(match_by_iou(page.regions, kept))
        predicted += len(kept)
    return prh(correct, predicted, sum(len(p.regions) for p in pages.pages))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=RUNS)
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--zooms", type=float, nargs="+", default=[1.0], help="sweep: page sizes to try, 1 is the original")
    ap.add_argument("--sample", type=int, default=1, help="sweep: use every Nth page")
    args = ap.parse_args()
    if args.sweep and args.split != "val":
        raise SystemExit("error: thresholds are chosen on validation only")
    dev, pages = device(), Pages(args.split)
    folder, (depth, _) = DATA / "detector" / args.name, RUNS[args.name]
    model = DBNet(pretrained=False, depth=depth)
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    model.to(dev).eval()

    settings_file = folder / "settings.json"
    if args.sweep:
        pages.pages = pages.pages[::args.sample]
        rows = []
        for zoom in args.zooms:
            grid = {pair: {} for pair in itertools.product((0.2, 0.3, 0.4), (1.5, 1.75, 2.0, 2.3))}
            for page, prob, size in probabilities(model, pages, dev, zoom):
                for (cut, grow), found in grid.items():
                    found[page.key] = regions(prob, size, cut=cut, min_score=0.3, grow=grow)
            new = [({"zoom": zoom, "cut": cut, "grow": grow, "min_score": round(float(m), 2)}, score(pages, found, m))
                   for (cut, grow), found in grid.items() for m in np.arange(0.3, 0.86, 0.05)]
            settings, result = max(new, key=lambda r: r[1]["H"])
            print(settings, {k: round(v, 2) for k, v in result.items()}, flush=True)
            rows += new
        settings, result = max(rows, key=lambda r: r[1]["H"])
        settings_file.write_text(json.dumps({"settings": settings, "val": result, "val_pages": len(pages.pages)}, indent=2))
        return

    found = detect(model, pages, dev, **json.loads(settings_file.read_text())["settings"])
    data = {k: [{"id": str(i), "polygon": p, "score": s} for i, (p, s) in enumerate(v)] for k, v in found.items()}
    (OUT / f"{args.split}_{args.name}.json").write_text(json.dumps({"device": str(dev), "pages": data}))
    print(args.name, args.split, {k: round(v, 2) for k, v in score(pages, found).items()})


if __name__ == "__main__":
    main()
