"""Run every model on the sample pages and save what the web app shows before any model is loaded.

    python web/export/samples.py          # needs web/export/export.py first, and baseline/serve.py running

`found` is what the browser computes on an upload: every region the detector scores above FLOOR, read by manga-ocr
fine-tuned here and as released. The app applies the confidence threshold and the linking rules itself.
"""

import json
import sys
import urllib.request
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "reader"), str(ROOT / "detector"), str(ROOT / "linker")]
from dbnet import MEAN, STD, DBNet, device, regions  # noqa: E402
from export import OUT, read_onnx, session  # noqa: E402
from model import DATA, Vocabulary, crop  # noqa: E402

SAMPLES = ROOT / "web" / "public" / "samples"
HEIGHT = 1170  # of a Manga109 page
FLOOR = 0.3  # the lowest confidence the app's slider offers


class Chain:
    def __init__(self):
        self.device, self.vocab = device(), Vocabulary()
        self.settings = json.loads((DATA / "detector" / "medium" / "settings.json").read_text())["settings"]
        self.zoom = self.settings.pop("zoom")
        self.net = DBNet(pretrained=False, depth=34)
        self.net.load_state_dict(torch.load(DATA / "detector" / "medium" / "best.pt", map_location="cpu", weights_only=True))
        self.net.to(self.device).eval()
        self.settings["min_score"] = FLOOR
        self.readers = {n: [session(OUT / f"{n}-{part}.onnx") for part in ("encoder", "decoder")] for n in ("tuned", "released")}

    @torch.no_grad()
    def detect(self, data):
        original = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = original.shape[:2]
        width = max(round(w * HEIGHT / h), 32)
        page = original if h == HEIGHT else cv2.resize(original, (width, HEIGHT), interpolation=cv2.INTER_AREA if h > HEIGHT else cv2.INTER_LINEAR)
        big = cv2.resize(page, None, fx=self.zoom, fy=self.zoom, interpolation=cv2.INTER_LINEAR)
        x = (torch.from_numpy(big).float() / 255 - torch.tensor(MEAN)) / torch.tensor(STD)
        bh, bw = big.shape[:2]
        padded = torch.zeros(-(-bh // 32) * 32, -(-bw // 32) * 32, 3)
        padded[:bh, :bw] = x
        prob = self.net(padded.permute(2, 0, 1)[None].to(self.device)).sigmoid()[0, 0, :bh, :bw].cpu().numpy()
        return (w, h), page, width, regions(prob, (width, HEIGHT), **self.settings)

    def __call__(self, data):
        (w, h), page, width, found = self.detect(data)
        crops = [crop(page, p) for p, _ in found]
        readings = {n: read_onnx(*reader, self.vocab, crops) if crops else [] for n, reader in self.readers.items()}
        return [{"id": str(i), "polygon": [[round(x * w / width, 1), round(y * h / HEIGHT, 1)] for x, y in p], "score": round(s, 3),
                 "readings": {n: {"text": r[i][0], "sure": r[i][1]} for n, r in readings.items()}} for i, (p, s) in enumerate(found)]


def main():
    import numpy as np
    chain = Chain()
    for name in ("blackjack-vol1-p39.jpg", "drawn.png"):
        data = (SAMPLES / name).read_bytes()
        with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765", data=data)) as reply:
            baseline = json.loads(reply.read())
        found = chain(np.frombuffer(data, np.uint8))
        (SAMPLES / f"{Path(name).stem}.json").write_text(json.dumps({"baseline": baseline, "found": found}, ensure_ascii=False))
        print(name, "baseline", [(r["text"], r["score"]) for r in baseline["regions"]], baseline["links"])
        for r in found:
            print("  ", r["score"], r["readings"]["tuned"], r["readings"]["released"])


if __name__ == "__main__":
    main()
