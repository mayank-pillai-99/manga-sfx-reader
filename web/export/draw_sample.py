"""Draw the second sample page: four sound effects lettered stroke by stroke, with no font.

    python web/export/draw_sample.py          # writes web/public/samples/drawn.png and its true words

It is drawn by this code, not by a person with a pen. Each character is a few brush strokes that wobble, so it looks
like nothing in the training data. The true words are known exactly.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "public" / "samples"
W, H, INK = 1131, 1600, 20
rng = np.random.default_rng(7)

# Strokes in a 100 x 100 box, in writing order.
DOTS = [[(78, 4), (86, 18)], [(92, 0), (100, 14)]]
LETTERS = {
    "ト": [[(38, 2), (39, 50), (37, 98)], [(40, 38), (62, 50), (80, 66)]],
    "ン": [[(12, 18), (24, 25), (34, 36)], [(14, 92), (48, 80), (76, 52), (92, 16)]],
    "サ": [[(4, 34), (50, 32), (96, 30)], [(28, 8), (29, 34), (30, 62)], [(70, 4), (71, 40), (62, 74), (40, 98)]],
    "ー": [[(50, 2), (53, 40), (48, 98)]],  # written downwards here
    "カ": [[(6, 32), (46, 30), (84, 28), (82, 62), (74, 94), (60, 86)], [(44, 4), (42, 40), (30, 74), (8, 98)]],
    "タ": [[(36, 4), (26, 28), (6, 52)], [(34, 20), (60, 19), (84, 18), (72, 54), (48, 82), (18, 100)], [(30, 44), (48, 54), (64, 68)]],
    "ッ": [[(16, 44), (22, 54), (26, 64)], [(44, 38), (49, 48), (53, 58)], [(84, 36), (76, 66), (58, 86), (36, 98)]],
    "ヒ": [[(20, 6), (19, 50), (24, 88), (56, 95), (90, 88)], [(84, 22), (54, 38), (22, 48)]],
}
VOICED = {"ド": "ト", "ザ": "サ", "ガ": "カ"}
HALF = {"ピ": "ヒ"}


def smooth(points):
    """A Catmull-Rom curve through the points, about one sample per pixel."""
    p = np.array([points[0], *points, points[-1]], float)
    out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        t = np.linspace(0, 1, max(int(np.linalg.norm(c - b)), 8), endpoint=False)[:, None]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack([*out, p[-1:]])


def brush(page, points, width, ink):
    curve = smooth(points)
    drift = np.cumsum(rng.normal(0, 0.08, curve.shape), 0)
    curve = curve + drift - np.linspace(0, 1, len(curve))[:, None] * drift[-1]
    for i, (x, y) in enumerate(curve):
        t = i / len(curve)
        r = width * (0.62 - 0.3 * t + 0.1 * math.sin(9 * t)) + rng.normal(0, 0.1)  # heavy start, thin tail
        cv2.circle(page, (round(x * 16), round(y * 16)), max(round(r * 16), 16), ink, -1, cv2.LINE_AA, 4)


def letter(page, char, x, y, size, width, tilt=0.0, ink=INK):
    base = VOICED.get(char) or HALF.get(char) or char
    strokes = LETTERS[base] + (DOTS if char in VOICED else [])
    if char in HALF:
        strokes = strokes + [[(94 + 8 * math.cos(a), 8 + 8 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)]]
    c, s, everything = math.cos(tilt), math.sin(tilt), []
    for stroke in strokes:
        p = (np.array(stroke, float) - 50) * size / 100 + rng.normal(0, size * 0.012, (len(stroke), 2))
        p = p @ np.array([[c, s], [-s, c]]) + (x, y)
        thin = 0.45 if char in HALF and len(stroke) == 9 else 0.8 if len(stroke) == 2 else 1
        brush(page, p, width * thin, ink)
        everything.append(p)
    return np.vstack(everything)


def word(page, text, start, step, size, width, tilt=0.0, ink=INK):
    points = [letter(page, ch, start[0] + i * step[0], start[1] + i * step[1], size * (0.72 if ch == "ッ" else 1), width, tilt, ink)
              for i, ch in enumerate(text)]
    hull = cv2.convexHull(np.vstack(points).astype(np.float32))[:, 0]
    middle = hull.mean(0)
    return {"text": text, "polygon": np.round(hull + (hull - middle) / np.linalg.norm(hull - middle, axis=1, keepdims=True) * width).astype(int).tolist()}


def line(page, *points, width=4, ink=INK):
    for a, b in zip(points, points[1:]):
        a, b = np.array(a, float), np.array(b, float)
        middle = (a + b) / 2 + rng.normal(0, 1.5, 2)
        brush(page, [a, middle, b], width, ink)


def main():
    page = np.full((H, W), 255, np.uint8)
    panels = [(50, 50, 1081, 540), (50, 575, 545, 1080), (580, 575, 1081, 1080), (50, 1115, 1081, 1550)]
    for x0, y0, x1, y1 in panels:
        line(page, (x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0), width=5)
    words = []

    # Panel 1: something heavy lands. The word is split in two pieces, far apart.
    for i in range(26):
        a = math.pi * (1.02 + 0.96 * i / 25)
        line(page, (565 + 210 * math.cos(a), 500 + 190 * math.sin(a)), (565 + rng.uniform(290, 380) * math.cos(a), 500 + rng.uniform(270, 380) * math.sin(a)), width=2)
    cv2.rectangle(page, (455, 330), (675, 500), 150, -1)
    line(page, (455, 330), (675, 330), (675, 500), (455, 500), (455, 330))
    line(page, (60, 502), (1070, 502))
    first = word(page, "ド", (240, 250), (0, 0), 270, 21, -0.12)
    second = word(page, "ンッ", (820, 235), (170, 60), 230, 19, 0.1)
    words.append({"text": "ドンッ", "parts": [first, second]})

    # Panel 2: rain on a roof.
    for _ in range(90):
        x, y, n = rng.uniform(75, 520), rng.uniform(600, 940), rng.uniform(25, 60)
        if not (320 < x < 485 and y < 945):  # room for the lettering
            line(page, (x, y), (x - n * 0.2, min(y + n, 1000)), width=1.6, ink=110)
    line(page, (60, 1070), (300, 960), (535, 1070))
    words.append({"text": "ザー", "parts": [word(page, "ザー", (400, 700), (0, 150), 125, 11)]})

    # Panel 3: a cup rattles on a table.
    line(page, (595, 985), (1070, 985))
    line(page, (740, 850), (755, 980), (875, 980), (890, 850), (740, 850))
    for dx in (-60, -40, 45, 65):
        x = 815 + dx + (90 if dx > 0 else -90) * 0.6
        line(page, (x, 880), (x + 9, 905), (x - 7, 930), (x + 5, 955), width=2.5)
    words.append({"text": "ガタッ", "parts": [word(page, "ガタッ", (690, 710), (130, -14), 125, 12, -0.08)]})

    # Panel 4: a flash in the dark, white on black.
    cv2.rectangle(page, (56, 1121), (1075, 1544), 35, -1)
    for i in range(14):
        a = 2 * math.pi * i / 14
        line(page, (270 + 40 * math.cos(a), 1330 + 40 * math.sin(a)), (270 + 135 * math.cos(a), 1330 + 135 * math.sin(a)), width=4, ink=240)
    words.append({"text": "ピカッ", "parts": [word(page, "ピカッ", (560, 1310), (185, 25), 175, 15, 0.06, ink=245)]})

    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "drawn.png"), page)
    (OUT / "drawn.truth.json").write_text(json.dumps(words, ensure_ascii=False))


if __name__ == "__main__":
    main()
