"""Run both chains on the sample pages and save the results the web app shows before any model is loaded.

    python web/export/samples.py          # needs baseline/serve.py running

`mine` is the Python version of what the browser runs: the larger detector, the fine-tuned reader and the linking rules.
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
from model import DATA, Vocabulary, build, crop, read  # noqa: E402
from rules import candidates, link  # noqa: E402
from sfxread.coo import Page, Region  # noqa: E402

SAMPLES = ROOT / "web" / "public" / "samples"
HEIGHT = 1170  # of a Manga109 page


class Chain:
    def __init__(self):
        self.device, self.vocab = device(), Vocabulary()
        self.settings = json.loads((DATA / "detector" / "medium" / "settings.json").read_text())["settings"]
        self.zoom = self.settings.pop("zoom")
        self.net = DBNet(pretrained=False, depth=34)
        self.net.load_state_dict(torch.load(DATA / "detector" / "medium" / "best.pt", map_location="cpu", weights_only=True))
        self.net.to(self.device).eval()
        self.reader = build(DATA / "reader" / "best.pt").to(self.device).eval()
        words = json.loads((ROOT / "web" / "app" / "words.json").read_text())
        self.rules, self.counts = words["rules"], words["counts"]

    @torch.no_grad()
    def __call__(self, data):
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
        polygons = [p for p, _ in regions(prob, (width, HEIGHT), **self.settings)]
        texts = read(self.reader, self.vocab, [crop(page, p) for p in polygons]) if polygons else []
        found = [Region(str(i), [tuple(q) for q in p], t) for i, (p, t) in enumerate(zip(polygons, texts))]
        links = link(candidates(Page("", width, HEIGHT, found, [])), Counts(self.counts), **self.rules)
        return {"regions": [{"id": r.id, "polygon": [[round(x * w / width, 1), round(y * h / HEIGHT, 1)] for x, y in r.polygon], "text": r.text}
                            for r in found], "links": [list(x) for x in links]}


class Counts(dict):
    def __missing__(self, _):
        return 0


def main():
    import numpy as np
    chain = Chain()
    for name in ("blackjack-vol1-p39.jpg", "drawn.png"):
        data = (SAMPLES / name).read_bytes()
        with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765", data=data)) as reply:
            baseline = json.loads(reply.read())
        mine = chain(np.frombuffer(data, np.uint8))
        (SAMPLES / f"{Path(name).stem}.json").write_text(json.dumps({"baseline": baseline, "mine": mine}, ensure_ascii=False))
        for who, result in (("baseline", baseline), ("mine", mine)):
            print(name, who, [r["text"] for r in result["regions"]], result["links"])


if __name__ == "__main__":
    main()
