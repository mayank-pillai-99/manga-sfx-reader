"""Seconds per page for one chain, on this machine, with nothing else running. Adds to results/latency.json.

    data/detector/.venv/bin/python scripts/latency.py mine PAGES       # my chain in PyTorch
    data/baseline/.venv/bin/python scripts/latency.py baseline PAGES   # the authors' chain, in its own environment

PAGES is a folder of page images. One untimed pass over all of them comes first, then three timed ones; each page
counts once, with its median.
"""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "latency.json"


def mine():
    sys.path[:0] = [str(ROOT / "web" / "export"), str(ROOT / "reader"), str(ROOT / "linker")]
    import cv2
    import numpy as np
    import torch
    from model import DATA, Vocabulary, build, crop, read
    from rules import candidates, link
    from samples import HEIGHT, Chain
    from sfxread.coo import Page, Region

    chain = Chain()
    chain.settings["min_score"] = 0.65
    reader, vocab = build(DATA / "reader" / "best.pt").to(chain.device).eval(), Vocabulary()
    words = json.loads((ROOT / "web" / "app" / "words.json").read_text())
    counts = type("Counts", (dict,), {"__missing__": lambda *_: 0})(words["counts"])

    def run(data):
        with torch.no_grad():
            t = [time.perf_counter()]
            _, page, _, found = chain.detect(np.frombuffer(data, np.uint8))
            t.append(time.perf_counter())
            texts = read(reader, vocab, [crop(page, p) for p, _ in found], batch=16) if found else []
            t.append(time.perf_counter())
            regions = [Region(str(i), [tuple(q) for q in p], s) for i, ((p, _), s) in enumerate(zip(found, texts))]
            link(candidates(Page("", page.shape[1], HEIGHT, regions, [])), counts, **words["rules"])
            t.append(time.perf_counter())
        return [b - a for a, b in zip(t, t[1:])], len(found)
    return run, "PyTorch, all stages on Apple graphics (MPS)" if chain.device.type == "mps" else f"PyTorch, all stages on {chain.device}"


def baseline():
    sys.path.insert(0, str(ROOT / "baseline"))
    from serve import Chain
    chain = Chain()

    def run(data):
        result = chain(data)
        return chain.times, len(result["regions"])
    return run, "PyTorch, detector on the processor, reader and linker on Apple graphics (MPS)"


if __name__ == "__main__":
    name, folder = sys.argv[1], Path(sys.argv[2])
    run, where = {"mine": mine, "baseline": baseline}[name]()
    pages = [p.read_bytes() for p in sorted(folder.glob("*.jpg"))]
    for p in pages:
        run(p)
    rounds = [[run(p) for p in pages] for _ in range(3)]
    stages = {s: [statistics.median(r[i][0][k] for r in rounds) for i in range(len(pages))] for k, s in enumerate(("detect", "read", "link"))}
    total = [statistics.median(sum(r[i][0]) for r in rounds) for i in range(len(pages))]
    result = json.loads(OUT.read_text()) if OUT.exists() else {}
    result[name] = {"where": where, "pages": len(pages), "regions": sum(n for _, n in rounds[0]),
                    **{f"{s}_s": round(statistics.median(v), 3) for s, v in stages.items()},
                    "total_s": round(statistics.median(total), 3), "fastest_page_s": round(min(total), 3), "slowest_page_s": round(max(total), 3)}
    OUT.write_text(json.dumps(result, indent=2))
    print(name, result[name])
