"""Read COO annotations.

A page is keyed "{book}_{page index}", the key the COO authors use.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

SPLITS = ("train", "val", "test")


@dataclass
class Region:
    id: str
    polygon: list[tuple[float, float]]
    text: str


@dataclass
class Page:
    key: str
    width: int
    height: int
    regions: list[Region] = field(default_factory=list)
    links: list[tuple[str, ...]] = field(default_factory=list)  # region ids in reading order


def _polygon(attrib: dict[str, str]) -> list[tuple[float, float]]:
    n = sum(1 for k in attrib if k.startswith("x"))
    points = [(int(attrib[f"x{i}"]), int(attrib[f"y{i}"])) for i in range(n)]
    if n == 2:  # rectangle stored as two opposite corners
        (x0, y0), (x1, y1) = points
        points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return points


def load_book(path: Path) -> list[Page]:
    root = ET.parse(path).getroot()
    pages = []
    for node in root.iter("page"):
        page = Page(
            key=f"{root.attrib['title']}_{node.attrib['index']}",
            width=int(node.attrib["width"]),
            height=int(node.attrib["height"]),
        )
        for child in node:
            if child.tag == "onomatopoeia":
                page.regions.append(Region(child.attrib["id"], _polygon(child.attrib), child.text or ""))
            elif child.tag.startswith("onomatopoeia_link"):
                n = sum(1 for k in child.attrib if k.startswith("link"))
                page.links.append(tuple(child.attrib[f"link{i}"] for i in range(n)))
            else:
                raise ValueError(f"{path.name}: unexpected element <{child.tag}>")
        pages.append(page)
    return pages


def books(root: Path, split: str) -> list[str]:
    text = (root / f"books_{split}.txt").read_text(encoding="utf-8-sig")
    return [line.strip() for line in text.splitlines() if line.strip()]


def load_split(root: Path, split: str) -> dict[str, Page]:
    return {
        page.key: page
        for book in books(root, split)
        for page in load_book(root / "annotations" / f"{book}.xml")
    }
