"""Training crops for the reader: true regions, with their polygons disturbed the way a detector disturbs them."""

import math
import random

import cv2
import numpy as np
import torch
from model import SIZE, Pages, Vocabulary, crop, tensor


def disturb(points):
    """Shift, resize and roughen a polygon. A detected one matches from IoU 0.5 up, so this goes about that far."""
    centre, extent = points.mean(0), np.ptp(points, axis=0)
    out = (points - centre) * np.random.uniform(0.85, 1.15, 2) + centre
    out += extent * np.random.uniform(-0.07, 0.07, 2)
    return out + np.random.normal(0, 0.02, points.shape) * math.sqrt(max(extent.prod(), 1))


def augment(image, polygon):
    points = np.asarray(polygon, float)
    if random.random() < 0.7:
        points = disturb(points)
    patch = crop(image, points, random.uniform(0.0, 0.12))
    if random.random() < 0.5:  # turn, slant and stretch a little; never mirror, since this is text
        a, s = math.radians(random.gauss(0, 6)), random.gauss(0, 0.08)
        c = np.float32([[0, 0], [SIZE, 0], [0, SIZE]]) - SIZE / 2
        m = np.array([[math.cos(a), -math.sin(a) + s], [math.sin(a), math.cos(a)]]) * random.uniform(0.85, 1.05)
        patch = cv2.warpAffine(patch, cv2.getAffineTransform(c + SIZE / 2, (c @ m.T + SIZE / 2).astype(np.float32)),
                               (SIZE, SIZE), borderValue=(255, 255, 255))
    if random.random() < 0.15:
        patch = 255 - patch
    if random.random() < 0.15:
        patch = cv2.GaussianBlur(patch, (0, 0), random.uniform(0.5, 2.0))
    if random.random() < 0.3:
        patch = np.clip(patch * random.uniform(0.6, 1.3) + random.uniform(-30, 30), 0, 255).astype(np.uint8)
    return patch


class Words(torch.utils.data.IterableDataset):
    """Shuffled training regions. A page is decoded once and gives all its regions, which mix in a buffer."""

    def __init__(self, epoch, buffer=1500):
        self.source, self.vocabulary, self.epoch, self.buffer = Pages("train"), Vocabulary(), epoch, buffer
        self.pages = [p for p in self.source.pages if p.regions]
        self.total = sum(len(p.regions) for p in self.pages)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        order = random.Random(self.epoch).sample(self.pages, len(self.pages))[worker::workers]
        random.seed(self.epoch * 100 + worker)
        np.random.seed(self.epoch * 100 + worker)
        held = []
        for page in order:
            image = self.source.image(page)
            held += [(augment(image, r.polygon), r.text) for r in page.regions]
            while len(held) > self.buffer // workers:
                yield self.sample(held)
        while held:
            yield self.sample(held)

    def sample(self, held):
        i = random.randrange(len(held))
        held[i], held[-1] = held[-1], held[i]
        patch, text = held.pop()
        return tensor([patch])[0], torch.tensor(self.vocabulary.encode(text))
