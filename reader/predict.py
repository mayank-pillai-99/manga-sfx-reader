"""Read test regions with manga-ocr, in the format baseline/run.py links and the scoring scripts score.

    python reader/predict.py --regions truth DBpp medium              # the fine-tuned reader
    python reader/predict.py --regions truth --model original         # manga-ocr as released
"""

import argparse
import json

from model import DATA, Pages, Vocabulary, build, crop, device, read

OUT = DATA / "baseline" / "out"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regions", nargs="+", required=True)
    ap.add_argument("--model", choices=("finetuned", "original"), default="finetuned")
    args = ap.parse_args()
    vocabulary, pages = Vocabulary(), Pages("test")
    model = (build(DATA / "reader" / "best.pt") if args.model == "finetuned" else build()).to(device()).eval()
    name = "mocr" if args.model == "finetuned" else "mocr0"
    for source in args.regions:
        found = {p.key: [{"id": r.id, "polygon": r.polygon} for r in p.regions] for p in pages.pages} if source == "truth" \
            else json.loads((OUT / f"test_{source}.json").read_text())["pages"]
        keys, crops = [], []
        for page in pages.pages:
            if found[page.key]:
                image = pages.image(page)
                keys += [(page.key, r["id"]) for r in found[page.key]]
                crops += [crop(image, r["polygon"]) for r in found[page.key]]
        out = {k: {} for k in found}
        for (key, region), text in zip(keys, read(model, vocabulary, crops), strict=True):
            out[key][region] = text
        (OUT / f"test_{name}_{source}.json").write_text(json.dumps({"pages": out}, ensure_ascii=False))
        print(name, source, len(crops), "regions", flush=True)
