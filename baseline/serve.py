"""Serve the baseline chain to web/export/samples.py: DBNet++, then the authors' reader and linker.

    data/baseline/.venv/bin/python baseline/serve.py            # http://127.0.0.1:8765, this machine only
    data/baseline/.venv/bin/python baseline/serve.py page.jpg   # print one page's result instead

POST an image and get {"regions": [{id, polygon, text, score}], "links": [[id, ...]]}, the format sfxread-eval scores.

Pages are resized to the height of Manga109's (1170 pixels) first. DBNet++ then sees them at the scale chosen on
validation, where a short side of 1152 was the height of a two-page spread.
"""

import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from PIL import Image

import authors
import dbnetpp

HEIGHT, PORT, LIMIT = 1170, 8765, 30_000_000


class Chain:
    def __init__(self):
        self.settings = json.loads((dbnetpp.OUT / "DBpp_settings.json").read_text())["settings"]
        self.short = self.settings.pop("short")
        # This environment's torchvision has no deformable convolution for Apple GPUs.
        self.device = "cpu" if authors.DEVICE.type == "mps" else authors.DEVICE
        self.dbnetpp = dbnetpp.build("DBpp").to(self.device)
        self.reader, self.features, self.linker = authors.Reader(), authors.Detector(), authors.Linker()
        self.lock = threading.Lock()

    def __call__(self, data):
        times = [time.perf_counter()]
        original = Image.open(io.BytesIO(data)).convert("RGB")
        width = max(round(original.width * HEIGHT / original.height), 32)
        page = original.resize((width, HEIGHT), Image.LANCZOS if original.height > HEIGHT else Image.BICUBIC)
        rgb = np.asarray(page)
        # The same number of pixels per letter as on a validation page, whatever the page's shape.
        short = max(round(self.short * min(width, HEIGHT) / HEIGHT / 32) * 32, 32)
        with self.lock:
            found = dbnetpp.regions(dbnetpp.probability(self.dbnetpp, rgb, short, self.device), (width, HEIGHT), **self.settings)
            best = sorted(range(len(found)), key=lambda i: -found[i][1])[:self.linker.MAX]  # the linker's limit
            found = [found[i] for i in sorted(best)]
            polygons = [p for p, _ in found]
            times.append(time.perf_counter())
            texts, links = [], []
            if polygons:
                crops = [self.reader.crop(rgb[:, :, ::-1], p) for p in polygons]
                for i in range(0, len(crops), 16):
                    texts += self.reader.read(crops[i:i + 16])
                times.append(time.perf_counter())
                boxes = [[min(x for x, _ in p), min(y for _, y in p), max(x for x, _ in p), max(y for _, y in p)] for p in polygons]
                png = io.BytesIO()
                page.save(png, "PNG")
                sample = {"texts": texts, "features": self.features.region_features(png.getvalue(), boxes),
                          "boxes": (np.array(boxes) / ([width, HEIGHT] * 2)).tolist()}
                links = self.linker.link([sample])[0]
        # A chain drops links with one fragment, an unknown one, or one that is already used, as in scripts/chain.py.
        used, kept = set(), []
        for link in links:
            if len(link) > 1 and len(set(link)) == len(link) and all(0 <= i < len(texts) for i in link) and not used & set(link):
                used |= set(link)
                kept.append([str(i) for i in link])
        times += [time.perf_counter()] * (4 - len(times))
        self.times = [b - a for a, b in zip(times, times[1:])]  # detect, read, link
        scale = (original.width / width, original.height / HEIGHT)
        return {"regions": [{"id": str(i), "polygon": [[round(x * scale[0], 1), round(y * scale[1], 1)] for x, y in p], "text": t, "score": round(float(s), 3)}
                            for i, ((p, s), t) in enumerate(zip(found, texts))], "links": kept}


def serve(chain):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size <= LIMIT:
                return self.reply(413, {"error": "Send one image, up to 30 MB."})
            try:
                start = time.time()
                result = chain(self.rfile.read(size))
                print(f"{len(result['regions'])} regions, {time.time() - start:.1f} s", flush=True)
            except (OSError, Image.DecompressionBombError):
                return self.reply(400, {"error": "That file could not be opened as an image."})
            self.reply(200, result)

        def do_GET(self):
            self.reply(200, {"ready": True})

        def reply(self, code, body):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    print(f"ready on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    chain = Chain()
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            with open(name, "rb") as f:
                print(json.dumps(chain(f.read()), ensure_ascii=False))
    else:
        serve(chain)
