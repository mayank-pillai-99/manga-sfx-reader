"""Read the drawn sample page's true regions with each reader alone, so the detector can't be the reason for a miss.

    data/detector/.venv/bin/python scripts/unfamiliar.py             # manga-ocr, fine-tuned here and as released
    data/baseline/.venv/bin/python scripts/unfamiliar.py --authors   # the authors' reader, in its own environment

Both add to results/unfamiliar.json. The page is five regions, so this explains one failure. It is not a rate.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SAMPLES, OUT = ROOT / "web" / "public" / "samples", ROOT / "results" / "unfamiliar.json"
page = Image.open(SAMPLES / "drawn.png").convert("RGB")
size = (round(page.width * 1170 / page.height), 1170)  # the scale every model works at
image = np.asarray(page.resize(size, Image.LANCZOS))
parts = [p for word in json.loads((SAMPLES / "drawn.truth.json").read_text()) for p in word["parts"]]
polygons = [[(x * size[0] / page.width, y * size[1] / page.height) for x, y in p["polygon"]] for p in parts]

readings = {}
if "--authors" in sys.argv:
    sys.path.insert(0, str(ROOT / "baseline"))
    import authors
    reader = authors.Reader()
    readings["Authors' reader"] = reader.read([reader.crop(image[:, :, ::-1], p) for p in polygons])
else:
    sys.path.insert(0, str(ROOT / "reader"))
    from model import BASE, DATA, Vocabulary, build, crop, read
    for name, weights in (("manga-ocr, fine-tuned here", DATA / "reader" / "best.pt"), ("manga-ocr as released", BASE / "pytorch_model.bin")):
        readings[name] = read(build(weights).eval(), Vocabulary(), [crop(image, p) for p in polygons], batch=8)

result = json.loads(OUT.read_text()) if OUT.exists() else {"drawn": [p["text"] for p in parts], "readings": {}}
for name, texts in readings.items():
    result["readings"][name] = texts
    print(name, texts, sum(a == b for a, b in zip(texts, result["drawn"])), "of", len(texts))
OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False))
