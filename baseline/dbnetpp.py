"""Run the DBNet++ or DBNet checkpoint from the COO authors' leaderboard, as a second detector for the baseline.

    python baseline/dbnetpp.py --split val --sample 5 --sweep    # choose the settings on validation
    python baseline/dbnetpp.py --split test                      # then run test once

The model code is imported from data/baseline/db (github.com/MhLiao/DB, no licence, so never copied here). The COO
authors do not say which test size or thresholds they used, so these are chosen on the validation split.
"""

import argparse
import itertools
import json
import math
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "detector"))
from data import DATA, Pages  # noqa: E402
from dbnet import device, regions  # noqa: E402
from predict import OUT, score  # noqa: E402


class ModulatedDeformConv(torch.nn.Module):
    """Stands in for their compiled CUDA op, quirk included.

    Their strided blocks compute offsets at full size and convolve with stride 2. The compiled op never checks this:
    it reads the start of the larger buffer as if it had the smaller shape. The weights were trained that way, so
    `head` does the same.
    """

    def __init__(self, inp, out, kernel_size, padding=0, stride=1, deformable_groups=1, bias=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(out, inp, kernel_size, kernel_size))
        self.stride, self.padding = stride, padding

    def forward(self, x, offset, mask):
        h, w = ((side + 2 * self.padding - 3) // self.stride + 1 for side in x.shape[2:])

        def head(t):
            return t.flatten(1)[:, :t.shape[1] * h * w].reshape(len(t), t.shape[1], h, w)

        offset, mask = head(offset), head(mask)
        return torchvision.ops.deform_conv2d(x, offset, self.weight, stride=self.stride, padding=self.padding, mask=mask)


def build(name):
    sys.path.insert(0, str(DATA / "baseline" / "db"))
    for module in ("assets", "assets.ops"):
        sys.modules[module] = types.ModuleType(module)
    sys.modules["assets.ops.dcn"] = types.ModuleType("assets.ops.dcn")
    sys.modules["assets.ops.dcn"].ModulatedDeformConv = ModulatedDeformConv
    from backbones.resnet import deformable_resnet50
    from decoders.seg_detector import SegDetector
    from decoders.seg_detector_asf import SegSpatialScaleDetector

    args = {"adaptive": True, "in_channels": [256, 512, 1024, 2048], "k": 50}
    decoder = SegDetector(**args) if name == "DB" else SegSpatialScaleDetector(**args, attention_type="scale_channel_spatial")
    model = torch.nn.ModuleDict({"backbone": deformable_resnet50(pretrained=False), "decoder": decoder})
    state = torch.load(DATA / "baseline" / "weights" / f"{name}.pth", map_location="cpu", weights_only=True)
    missing, extra = model.load_state_dict({k.removeprefix("model.module."): v for k, v in state.items()}, strict=False)
    if [k for k in missing if not k.startswith(("backbone.fc", "backbone.smooth"))] or extra:
        raise SystemExit(f"error: checkpoint does not fit: missing {missing}, extra {extra}")
    return model.eval()


@torch.no_grad()
def probability(model, rgb, short, dev):
    """Their demo.py: BGR image, RGB-ordered means, short side fixed, long side rounded up to 32."""
    h, w = rgb.shape[:2]
    scale = short / min(h, w)
    size = [short if side == min(h, w) else math.ceil(scale * side / 32) * 32 for side in (w, h)]
    x = cv2.resize(rgb[:, :, ::-1].astype(np.float32), size)
    x = (x - np.float32([122.67891434, 116.66876762, 104.00698793])) / 255
    x = torch.from_numpy(x.transpose(2, 0, 1).copy())[None].to(dev)
    return model["decoder"](model["backbone"](x))[0, 0].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("DBpp", "DB"), default="DBpp")
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--sample", type=int, default=1, help="use every Nth page")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()
    if args.sweep and args.split != "val" or args.split == "test" and args.sample != 1:
        raise SystemExit("error: settings are chosen on validation only, and test is always run in full")
    dev, pages = device(), Pages(args.split)
    pages.pages = pages.pages[::args.sample]
    model = build(args.model).to(dev)
    saved = OUT / f"{args.model}_settings.json"

    if args.sweep:
        grid = {key: {} for key in itertools.product((736, 960, 1152, 1440), (0.2, 0.3), (1.5, 2.0))}
        for page in pages.pages:
            image = pages.image(page)
            maps = {}
            for (short, cut, grow), found in grid.items():
                if short not in maps:
                    maps[short] = probability(model, image, short, dev)
                found[page.key] = regions(maps[short], image.shape[1::-1], cut=cut, min_score=0.3, grow=grow)
        rows = [({"short": short, "cut": cut, "grow": grow, "min_score": round(float(m), 2)}, score(pages, found, m))
                for (short, cut, grow), found in grid.items() for m in np.arange(0.3, 0.86, 0.05)]
        for short in (736, 960, 1152, 1440):
            settings, result = max((r for r in rows if r[0]["short"] == short), key=lambda r: r[1]["H"])
            print(settings, {k: round(v, 2) for k, v in result.items()})
        settings, result = max(rows, key=lambda r: r[1]["H"])
        saved.write_text(json.dumps({"settings": settings, "val": result, "val_pages": len(pages.pages)}, indent=2))
        return

    settings = json.loads(saved.read_text())["settings"]
    short = settings.pop("short")
    found = {}
    for page in pages.pages:
        image = pages.image(page)
        found[page.key] = regions(probability(model, image, short, dev), image.shape[1::-1], **settings)
    data = {k: [{"id": str(i), "polygon": p, "score": s} for i, (p, s) in enumerate(v)] for k, v in found.items()}
    (OUT / f"{args.split}_{args.model}.json").write_text(json.dumps({"device": str(dev), "pages": data}))
    print(args.model, args.split, {k: round(v, 2) for k, v in score(pages, found).items()})


if __name__ == "__main__":
    main()
