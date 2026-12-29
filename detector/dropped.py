"""Count the regions that detector/dbnet.py drops by accident, and what keeping them would change. Writes results/dropped.json.

    python detector/dropped.py medium

Growing a region's outline can leave a stray sliver beside it. regions() then sees two pieces and drops both. This
compares it with keeping the largest piece. Nothing published uses the second version.
"""

import json
import sys

import cv2
import numpy as np
import torch

import dbnet
from data import DATA, Pages
from predict import RUNS, probabilities, score

offset = dbnet.offset


def size(piece):
    return abs(cv2.contourArea(piece.astype(np.int32)))


def largest(points, distance):
    return [max(offset(points, distance), key=size)]


if __name__ == "__main__":
    name = sys.argv[1]
    folder, pages, device = DATA / "detector" / name, Pages("test"), dbnet.device()
    net = dbnet.DBNet(pretrained=False, depth=RUNS[name][0])
    net.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    net.to(device).eval()
    settings = json.loads((folder / "settings.json").read_text())["settings"]
    found = {"published": {}, "fixed": {}}
    for page, prob, shape in probabilities(net, pages, device, settings.pop("zoom")):
        for version, way in (("published", offset), ("fixed", largest)):
            dbnet.offset = way
            found[version][page.key] = dbnet.regions(prob, shape, **settings)
    result = {v: score(pages, f) for v, f in found.items()}
    result["dropped"] = result["fixed"]["predicted"] - result["published"]["predicted"]
    result["dropped_correct"] = result["fixed"]["correct"] - result["published"]["correct"]
    (DATA.parent / "results" / "dropped.json").write_text(json.dumps(result, indent=2))
    print(result)
