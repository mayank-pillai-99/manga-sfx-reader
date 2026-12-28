"""Export this repo's detector and reader to ONNX for the web app, and check them against PyTorch.

    python web/export/export.py          # writes web/public/models (not in git)

The weights were trained on Manga109, so they are not published: each user exports their own copy. The reader is
stored with 8-bit weights, which makes it four times smaller. The check reports how many validation readings change.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "reader"), str(ROOT / "detector"), str(ROOT / "linker")]
from dbnet import MEAN, STD, DBNet  # noqa: E402
from model import DATA, PAD, START, UNK, Pages, Vocabulary, build, crop, read, tensor  # noqa: E402
from rules import vocabulary  # noqa: E402
from sfxread.coo import load_split  # noqa: E402

OUT = ROOT / "web" / "public" / "models"


class Inside(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, page):
        return self.net(page).sigmoid()


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, crops):
        return self.model.encoder(crops).last_hidden_state


class Decoder(torch.nn.Module):
    """Scores for the next character, given the ones so far."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, seen):
        return self.model.decoder(input_ids=ids, encoder_hidden_states=seen, use_cache=False).logits[:, -1]


def export(module, inputs, name, names, output, axes):
    with torch.no_grad():
        torch.onnx.export(module, inputs, str(OUT / name), input_names=names, output_names=[output], dynamic_axes=axes,
                          opset_version=17, dynamo=False)


def session(name):
    return ort.InferenceSession(str(OUT / name), providers=["CPUExecutionProvider"])


def read_onnx(encoder, decoder, vocab, patches):
    seen = encoder.run(None, {"crops": tensor(patches).numpy()})[0]
    ids = np.full((len(patches), 2), START, np.int64)
    for _ in range(29):
        scores = decoder.run(None, {"ids": ids, "seen": seen})[0]
        scores[:, [PAD, UNK, START, 4]] = -np.inf
        ids = np.concatenate([ids, scores.argmax(1)[:, None]], 1)
        if (ids == 3).any(1).all():
            break
    return [vocab.decode(row[2:]) for row in ids.tolist()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vocab, settings = Vocabulary(), json.loads((DATA / "detector" / "medium" / "settings.json").read_text())["settings"]
    net = DBNet(pretrained=False, depth=34)
    net.load_state_dict(torch.load(DATA / "detector" / "medium" / "best.pt", map_location="cpu", weights_only=True))
    export(Inside(net).eval(), (torch.zeros(1, 3, 640, 480),), "detector.onnx", ["page"], "inside",
           {"page": {2: "height", 3: "width"}, "inside": {2: "height", 3: "width"}})
    model = build(DATA / "reader" / "best.pt").eval()
    # PyTorch's readings, taken first: the exporter changes the model it traces.
    pages = Pages("val")
    pages.pages = [p for p in pages.pages if p.regions][::12]
    patches, truth = [], []
    for page in pages.pages:
        image = pages.image(page)
        patches += [crop(image, r.polygon) for r in page.regions]
        truth += [r.text for r in page.regions]
    patches, truth = patches[:400], truth[:400]
    before = read(model, vocab, patches)
    export(Encoder(model), (torch.zeros(2, 3, 224, 224),), "encoder-full.onnx", ["crops"], "seen", {"crops": {0: "n"}, "seen": {0: "n"}})
    export(Decoder(model), (torch.full((2, 3), START), torch.zeros(2, 197, 768)), "decoder-full.onnx", ["ids", "seen"], "scores",
           {"ids": {0: "n", 1: "length"}, "seen": {0: "n"}, "scores": {0: "n"}})
    for part in ("encoder", "decoder"):
        quantize_dynamic(OUT / f"{part}-full.onnx", OUT / f"{part}.onnx", weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gather"] if part == "decoder" else ["MatMul"])

    rules = json.loads((ROOT / "linker" / "settings.json").read_text())["chain"]
    counts = {w: n for w, n in vocabulary(load_split(DATA / "coo", "train")).items()}
    (OUT / "reader.json").write_text(json.dumps({"mean": MEAN, "std": STD, "detector": settings, "tokens": vocab.tokens}, ensure_ascii=False))
    (ROOT / "web" / "app" / "words.json").write_text(json.dumps({"rules": rules, "counts": dict(sorted(counts.items(), key=lambda c: (-c[1], c[0])))}, ensure_ascii=False))

    # Check: the detector's map on noise, and the readings on some validation regions.
    x = torch.rand(1, 3, 320, 224) * 4 - 2
    with torch.no_grad():
        gap = np.abs(session("detector.onnx").run(None, {"page": x.numpy()})[0] - Inside(net).eval()(x).numpy()).max()
    full, small = ([t for i in range(0, len(patches), 50) for t in read_onnx(session(f"encoder{s}.onnx"), session(f"decoder{s}.onnx"), vocab, patches[i:i + 50])]
                   for s in ("-full", ""))
    right = {n: sum(a == b for a, b in zip(t, truth)) for n, t in (("PyTorch", before), ("ONNX", full), ("ONNX, 8-bit", small))}
    print(f"detector: largest difference {gap:.1e}")
    print(f"reader, right of {len(truth)} validation regions: {right}; 8-bit changes {sum(a != b for a, b in zip(before, small))} readings")
    for f in sorted(OUT.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
