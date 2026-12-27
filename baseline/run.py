"""Run the COO authors' released models on one split, one stage per command.

    data/baseline/.venv/bin/python baseline/run.py detect
    data/baseline/.venv/bin/python baseline/run.py read  --regions truth|detected|DBpp|medium|small
    data/baseline/.venv/bin/python baseline/run.py link  --regions truth|detected|DBpp|medium|small --texts truth|read|mocr

`detected` is the MTSv3 detector run by the first command. Any other name reads that detector's saved regions from
data/baseline/out/<split>_<name>.json: `DBpp` from baseline/dbnetpp.py, `medium` and `small` from detector/predict.py.

Results are cached as JSON in data/baseline/out. `scripts/score_baseline.py` turns them into scores.
"""

import argparse
import json
import time

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

import authors
from sfxread.coo import load_split

OUT = authors.ROOT / "baseline" / "out"


def save(name, data, seconds, pages):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"device": str(authors.DEVICE), "seconds": seconds, "pages": data}, ensure_ascii=False))
    print(f"{name}: {len(data)} pages, {seconds:.0f} s, {1000 * seconds / max(pages, 1):.0f} ms per page on {authors.DEVICE}")


def load(name):
    return json.loads((OUT / f"{name}.json").read_text())["pages"]


def regions_for(source, split, truth):
    if source == "truth":
        return {k: [{"id": r.id, "polygon": r.polygon} for r in p.regions] for k, p in truth.items()}
    return load(f"{split}_{source}")


def bounds(polygon):
    xs, ys = zip(*polygon)
    return [min(xs), min(ys), max(xs), max(ys)]


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("detect", "read", "link"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--regions", default="truth")
    ap.add_argument("--texts", choices=("truth", "read", "mocr"), default="truth",
                    help="link: whose readings to use; mocr is reader/predict.py")
    ap.add_argument("--label-rotation", action="store_true",
                    help="read --regions truth the way the authors' test loader does: it turns tall crops by 90 degrees when "
                         "the TRUE text has 3 or more characters, which a real system cannot know")
    ap.add_argument("--pages", type=int, help="only the first N pages, for a quick look")
    ap.add_argument("--only", nargs="+", help="link: only these pages; prints the result instead of saving it")
    args = ap.parse_args()

    if args.label_rotation and args.regions != "truth":
        raise SystemExit("error: --label-rotation needs --regions truth")
    if args.only and args.stage != "link":
        raise SystemExit("error: --only works with link")
    truth = load_split(authors.ROOT / "coo", args.split)
    if args.pages:  # keep a partial run away from the full results
        OUT = OUT / f"first_{args.pages}"
    keys = args.only or list(truth)[:args.pages]
    images = authors.Images()
    out, seconds = {}, 0.0

    if args.stage == "detect":
        model = authors.Detector()
        for key in tqdm(keys, mininterval=20):
            jpeg = images(key)
            t = time.perf_counter()
            found = model.detect(jpeg)
            seconds += time.perf_counter() - t
            out[key] = [{"id": str(i), **r} for i, r in enumerate(found)]
        return save(f"{args.split}_detected", out, seconds, len(keys))

    regions = regions_for(args.regions, args.split, truth)
    if args.stage == "read":
        model = authors.Reader()
        jobs = []
        t = time.perf_counter()
        for key in keys:
            out[key] = {}
            if regions[key]:
                bgr = cv2.imdecode(np.frombuffer(images(key), np.uint8), cv2.IMREAD_COLOR)
                crops = [model.crop(bgr, r["polygon"]) for r in regions[key]]
                if args.label_rotation:
                    crops = [c.transpose(Image.ROTATE_90) if len(r.text) >= 3 and c.height > c.width else c
                             for c, r in zip(crops, truth[key].regions, strict=True)]
                jobs += [(key, r["id"], c) for r, c in zip(regions[key], crops)]
        for i in tqdm(range(0, len(jobs), 16), mininterval=20):  # one batch size: Apple GPUs recompile for each new one
            batch = jobs[i:i + 16]
            crops = [c for _, _, c in batch]
            texts = model.read(crops + crops[-1:] * (16 - len(crops)))
            for (key, region, _), text in zip(batch, texts):
                out[key][region] = text
        seconds = time.perf_counter() - t
        name = f"{args.split}_read_{args.regions}" + ("_label_rotation" if args.label_rotation else "")
        return save(name, out, seconds, len(keys))

    if args.texts != "truth":
        texts = load(f"{args.split}_{args.texts}_{args.regions}")
    elif args.regions == "truth":
        texts = {k: {r.id: r.text for r in p.regions} for k, p in truth.items()}
    else:
        raise SystemExit("error: detected regions have no true text; use --texts read or mocr")
    detector, linker = authors.Detector(), authors.Linker()
    # Region features depend only on the regions, so passes over the same regions share them.
    cache = OUT / f"{args.split}_features_{args.regions}.npz"
    known = dict(np.load(cache)) if args.regions == "truth" and cache.exists() else {}
    reused = len(known)
    for key in tqdm(keys, mininterval=20):
        jpeg, page = images(key), truth[key]
        t = time.perf_counter()
        used = regions[key]
        if len(used) > linker.MAX and args.regions == "truth":
            used = used[:linker.MAX]  # their processors cut to the first 75 tokens
        elif len(used) > linker.MAX:  # their extraction script keeps the 75 highest scores
            best = sorted(range(len(used)), key=lambda i: -used[i]["score"])[:linker.MAX]
            used = [used[i] for i in sorted(best)]
        sample = {"texts": [texts[key][r["id"]] for r in used]}
        if used:
            boxes = [bounds(r["polygon"]) for r in used]
            if key not in known:
                known[key] = detector.region_features(jpeg, boxes)
            sample["features"] = known[key]
            sample["boxes"] = (np.array(boxes) / ([page.width, page.height] * 2)).tolist()
        links = linker.link([sample])[0]
        seconds += time.perf_counter() - t
        out[key] = [[used[i]["id"] if 0 <= i < len(used) else None for i in link] for link in links]
    if args.only:
        return print(out, f"{seconds:.1f} s")
    if args.regions == "truth" and len(known) > reused:
        np.savez(cache, **known)
    if reused:
        print("region features came from an earlier pass, so the time below leaves them out")
    save(f"{args.split}_link_{args.regions}_{args.texts}", out, seconds, len(keys))


if __name__ == "__main__":
    main()
