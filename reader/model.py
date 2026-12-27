"""manga-ocr (kha-white/manga-ocr-base, Apache-2.0) with a character vocabulary and a fixed-size greedy decoder."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyclipper
import torch
from transformers import VisionEncoderDecoderConfig, VisionEncoderDecoderModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "detector"))
from data import DATA, Pages  # noqa: E402, F401
from dbnet import device  # noqa: E402, F401

BASE = DATA / "reader" / "manga-ocr-base"
SIZE, MAX = 224, 31  # image side; longest training text is 28 characters, plus two starts and an end
PAD, UNK, START, END = 0, 1, 2, 3


class Vocabulary:
    """manga-ocr's own characters. The few COO characters it lacks take over its unused slots."""

    EXTRA = "゛゜ゔ♩♪♫♬"

    def __init__(self):
        self.tokens = (BASE / "vocab.txt").read_text(encoding="utf-8").split("\n")[:6144]
        free = (i for i, t in enumerate(self.tokens) if t.startswith("<unused"))
        for c in self.EXTRA:
            if c not in self.tokens:
                self.tokens[next(free)] = c
        self.ids = {t: i for i, t in enumerate(self.tokens)}

    def encode(self, text):
        # Two start tokens: manga-ocr was trained to emit the first one itself.
        ids = [START, START] + [self.ids.get(c, UNK) for c in text][:MAX - 3] + [END]
        return ids + [PAD] * (MAX - len(ids))

    def decode(self, ids):
        text = ""
        for i in ids:
            if i == END:
                break
            if i > 4:
                text += self.tokens[i].removeprefix("##")
        return text


def build(weights=BASE / "pytorch_model.bin"):
    config = VisionEncoderDecoderConfig.from_dict(json.loads((BASE / "config.json").read_text()))
    model = VisionEncoderDecoderModel(config)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    missing, extra = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if "pooler" not in k and not k.startswith("decoder.cls.predictions.decoder")]
    if missing or [k for k in extra if "pooler" not in k and "position_ids" not in k]:
        raise SystemExit(f"error: checkpoint does not fit: missing {missing[:3]}, extra {extra[:3]}")
    model.decoder.tie_weights()
    return model


def crop(image, polygon, margin=0.06):
    """The region's bounding box, squashed to a square as manga-ocr expects. Pixels outside the polygon are faded.

    Sound effects often overlap each other's boxes. Fading, rather than erasing, keeps strokes that a detected
    polygon cuts off.
    """
    points = np.asarray(polygon, float)
    side = np.sqrt(max(cv2.contourArea(points.astype(np.float32)), 1))
    pad = margin * side + 1
    (x0, y0), (x1, y1) = np.floor(points.min(0) - pad).astype(int), np.ceil(points.max(0) + pad).astype(int)
    h, w = image.shape[:2]
    x0, y0, x1, y1 = max(min(x0, w - 2), 0), max(min(y0, h - 2), 0), min(max(x1, 2), w), min(max(y1, 2), h)
    patch = image[y0:y1, x0:x1]
    grower = pyclipper.PyclipperOffset()
    grower.AddPath(np.round((points - (x0, y0)) * 8).astype(int).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    mask = np.zeros(patch.shape[:2], np.uint8)
    for path in grower.Execute(pad * 8):
        cv2.fillPoly(mask, [np.round(np.array(path) / 8).astype(np.int32)], 1)
    patch = np.where(mask[:, :, None] == 1, patch, 255 - (255 - patch.astype(int)) // 4).astype(np.uint8)
    small = min(patch.shape[:2]) > SIZE
    return cv2.resize(patch, (SIZE, SIZE), interpolation=cv2.INTER_AREA if small else cv2.INTER_LINEAR)


def tensor(patches):
    x = torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1


@torch.no_grad()
def read(model, vocabulary, patches, batch=64):
    """Greedy reading. Batches are padded to one size, because Apple GPUs recompile for each new one."""
    dev, texts = next(model.parameters()).device, []
    for i in range(0, len(patches), batch):
        part = patches[i:i + batch]
        seen = model.encoder(tensor(part + part[-1:] * (batch - len(part))).to(dev)).last_hidden_state
        ids = torch.full((batch, MAX), PAD, device=dev)
        ids[:, :2] = START
        done = torch.zeros(batch, dtype=torch.bool, device=dev)
        for n in range(2, MAX):
            out = model.decoder(input_ids=ids, attention_mask=(torch.arange(MAX, device=dev) < n).long().expand(batch, -1),
                                encoder_hidden_states=seen, use_cache=False).logits[:, n - 1]
            out[:, [PAD, UNK, START, 4]] = -torch.inf
            ids[:, n] = torch.where(done, PAD, out.argmax(-1))
            done |= ids[:, n] == END
            if done.all():
                break
        texts += [vocabulary.decode(row[2:]) for row in ids.tolist()[:len(part)]]
    return texts
