"""A small DBNet-style text detector: ResNet-18 or ResNet-34, a feature pyramid and two pixel heads.

Written from the paper (Liao et al., AAAI 2020, arXiv 1911.08947). The authors' repo has no licence, so none of
its code is used here. The network predicts, per pixel, whether it is inside a shrunken sound-effect region, and
a local threshold that sharpens the borders during training. Regions are then read off the first map.
"""

import cv2
import numpy as np
import pyclipper
import torch
import torch.nn.functional as F
import torchvision
from shapely.geometry import Polygon
from torch import nn

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _head(channels):
    small = channels // 4
    return nn.Sequential(
        nn.Conv2d(channels, small, 3, padding=1, bias=False), nn.BatchNorm2d(small), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(small, small, 2, 2, bias=False), nn.BatchNorm2d(small), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(small, 1, 2, 2))


class DBNet(nn.Module):
    def __init__(self, pretrained=True, channels=128, depth=18):
        super().__init__()
        net = getattr(torchvision.models, f"resnet{depth}")(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.lateral = nn.ModuleList(nn.Conv2d(c, channels, 1, bias=False) for c in (64, 128, 256, 512))
        self.smooth = nn.ModuleList(nn.Conv2d(channels, channels // 4, 3, padding=1, bias=False) for _ in range(4))
        self.inside, self.border = _head(channels), _head(channels)

    def grow_from(self, state):
        """Load a trained ResNet-18 version into this deeper one, without changing its output.

        The first two blocks of each stage take the trained weights. Each extra block starts as the identity: its last
        normalisation scales by zero.
        """
        missing, extra = self.load_state_dict(state, strict=False)
        assert not extra and all(k.startswith("stages.") for k in missing), (missing, extra)
        for stage in self.stages:
            for block in stage[2:]:
                nn.init.zeros_(block.bn2.weight)
                nn.init.zeros_(block.bn2.bias)

    def forward(self, x):
        """Logits at input size. In training mode, also the logits of the threshold map."""
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        maps = [lateral(f) for lateral, f in zip(self.lateral, features)]
        for i in (2, 1, 0):
            maps[i] = maps[i] + F.interpolate(maps[i + 1], scale_factor=2, mode="nearest")
        fused = torch.cat([F.interpolate(s(m), scale_factor=2 ** i, mode="nearest") if i else s(m)
                           for i, (s, m) in enumerate(zip(self.smooth, maps))], 1)
        inside = self.inside(fused)
        return (inside, self.border(fused)) if self.training else inside


def loss(inside, border, target):
    """Hard-negative BCE on the region map, dice on the sharpened map, L1 on the threshold map (weights 5, 1, 10)."""
    region, valid, threshold, near = target.unbind(1)
    inside, border = inside[:, 0].float(), border[:, 0].float()
    bce = F.binary_cross_entropy_with_logits(inside, region, reduction="none") * valid
    positive = region * valid
    n = positive.sum()
    hardest = (bce * (1 - region)).flatten().topk(int(max(3 * n.item(), 1000))).values
    bce = ((bce * positive).sum() + hardest.sum()) / (n + len(hardest))
    limit = border.sigmoid()
    sharp = torch.sigmoid(50 * (inside.sigmoid() - limit))
    dice = 1 - 2 * (sharp * positive).sum() / ((sharp * valid).sum() + n + 1e-6)
    l1 = ((limit - threshold).abs() * near).sum() / (near.sum() + 1e-6)
    return 5 * bce + dice + 10 * l1


def offset(points, distance):
    clipper = pyclipper.PyclipperOffset()
    clipper.AddPath(np.round(points).astype(int).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    return [np.array(p) for p in clipper.Execute(distance)]


def regions(prob, size, cut=0.3, min_score=0.5, grow=2.0, limit=1000):
    """Read (polygon, score) pairs off a probability map, scaled to the page's (width, height)."""
    h, w = prob.shape
    contours, _ = cv2.findContours((prob > cut).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for contour in contours[:limit]:
        points = cv2.approxPolyDP(contour, 0.002 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        if len(points) < 4:
            continue
        x, y = points.min(0)
        x1, y1 = points.max(0) + 1
        mask = np.zeros((y1 - y, x1 - x), np.uint8)
        cv2.fillPoly(mask, [(points - (x, y)).astype(np.int32)], 1)
        score = cv2.mean(prob[y:y1, x:x1], mask)[0]
        if score < min_score:
            continue
        shape = Polygon(points)
        grown = offset(points, shape.area * grow / shape.length)
        if len(grown) != 1 or min(cv2.minAreaRect(grown[0].astype(np.float32))[1]) < 5:
            continue
        polygon = np.clip(np.round(grown[0] * (size[0] / w, size[1] / h)), 0, size)
        out.append((polygon.tolist(), float(score)))
    return out


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
