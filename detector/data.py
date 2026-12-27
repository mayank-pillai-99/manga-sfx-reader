"""COO pages from the Manga109 zip, as training crops with DBNet targets.

Images and labels both come from the zip, not from the GitHub labels: the 2026 release resized the 98 pages of
PrayerHaNemurenai, and only the zip's labels were rescaled with them.
"""

import math
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely.geometry import Polygon

from dbnet import MEAN, STD, offset
from sfxread.coo import books, load_book

DATA = Path(__file__).resolve().parents[1] / "data"
ZIP = DATA / "manga109" / "Manga109_released_2026_05_21.zip"


class Pages:
    def __init__(self, split):
        self.names, self.zip = books(DATA / "coo", split), None
        with zipfile.ZipFile(ZIP) as z:
            self.pages = [p for b in self.names for p in load_book(z.open(f"{ZIP.stem}/annotations_COO/{b}.xml"))]

    def image(self, page):
        if self.zip is None:  # opened once per loader process
            self.zip = zipfile.ZipFile(ZIP)
        book, index = page.key.rsplit("_", 1)
        data = self.zip.read(f"{ZIP.stem}/images/{book}/{int(index):03}.jpg")
        return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def __getstate__(self):
        return {**self.__dict__, "zip": None}


def targets(polygons, size, shrink=0.4):
    """Four maps: inside the shrunken region, pixels that count, threshold value, pixels where it counts."""
    region, valid = np.zeros((size, size), np.uint8), np.ones((size, size), np.uint8)
    threshold, near = np.zeros((size, size), np.float32), np.zeros((size, size), np.uint8)
    for points in polygons:
        x0, y0 = points.min(0)
        x1, y1 = points.max(0)
        if x1 < 0 or y1 < 0 or x0 >= size or y0 >= size:
            continue
        shape = Polygon(points)
        distance = shape.area * (1 - shrink ** 2) / max(shape.length, 1)
        small = offset(points, -distance)
        if min(x1 - x0, y1 - y0) < 6 or not small:
            cv2.fillPoly(valid, [np.round(points).astype(np.int32)], 0)
            continue
        cv2.fillPoly(region, [p.astype(np.int32) for p in small], 1)
        pad = int(distance) + 2
        left, top = max(int(x0) - pad, 0), max(int(y0) - pad, 0)
        right, bottom = min(int(x1) + pad, size), min(int(y1) + pad, size)
        if right <= left or bottom <= top:
            continue
        line = np.ones((bottom - top, right - left), np.uint8)
        cv2.polylines(line, [np.round(points - (left, top)).astype(np.int32)], True, 0)
        if line.all():
            continue
        far = cv2.distanceTransform(line, cv2.DIST_L2, 3) / max(distance, 1)
        view = threshold[top:bottom, left:right]
        np.maximum(view, np.clip(1 - far, 0, 1), out=view)
        near[top:bottom, left:right] |= (far < 1).astype(np.uint8)
    return np.stack([region, valid, threshold * 0.4 + 0.3, near]).astype(np.float32)


def degrade(crop):
    """Now and then: white on black, a soft scan, or a noisy one."""
    if random.random() < 0.1:
        crop = 255 - crop
    if random.random() < 0.15:
        crop = cv2.GaussianBlur(crop, (0, 0), random.uniform(0.5, 1.5))
    if random.random() < 0.15:
        noise = np.random.normal(0, random.uniform(4, 15), crop.shape[:2])[:, :, None]
        crop = np.clip(crop + noise, 0, 255).astype(np.uint8)
    return crop


class Crops(torch.utils.data.Dataset):
    def __init__(self, split="train", size=640, scales=(0.5, 1.6), harder=False):
        self.source, self.size, self.scales, self.harder = Pages(split), size, scales, harder

    def __len__(self):
        return len(self.source.pages)

    def __getitem__(self, i):
        page, size = self.source.pages[i], self.size
        image = self.source.image(page)
        h, w = image.shape[:2]
        scale = math.exp(random.uniform(*map(math.log, self.scales)))
        angle = math.radians(random.uniform(-10, 10))
        flip = random.choice((-1, 1))
        polygons = [np.array(r.polygon, float) for r in page.regions]
        if polygons and random.random() < 0.8:  # most crops hold at least one region
            points = random.choice(polygons)
            slack = size / scale * 0.35
            cx, cy = points.mean(0) + (random.uniform(-slack, slack), random.uniform(-slack, slack))
        else:
            cx, cy = random.uniform(0, w), random.uniform(0, h)
        half = size / scale / 2  # stay on the page where it is large enough
        cx = min(max(cx, half), w - half) if w > 2 * half else w / 2
        cy = min(max(cy, half), h - half) if h > 2 * half else h / 2
        a, b = scale * math.cos(angle), scale * math.sin(angle)
        stretch = math.exp(random.uniform(-0.2, 0.2)) if self.harder else 1
        m = np.array([[a * flip * stretch, -b, 0], [b * flip * stretch, a, 0]])
        m[:, 2] = size / 2 - m[:, :2] @ (cx, cy)
        crop = cv2.warpAffine(image, m, (size, size), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                              borderValue=(255, 255, 255))
        if self.harder:
            crop = degrade(crop)
        crop = np.clip(crop * random.uniform(0.7, 1.3) + random.uniform(-20, 20), 0, 255).astype(np.float32)
        moved = [p @ m[:, :2].T + m[:, 2] for p in polygons]
        crop = (crop / 255 - MEAN) / STD
        return torch.from_numpy(crop.transpose(2, 0, 1).astype(np.float32)), torch.from_numpy(targets(moved, size))
