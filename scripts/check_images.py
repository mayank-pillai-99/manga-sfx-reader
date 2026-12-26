"""Check that every COO page has a Manga109 image of the size it was annotated at.

    python scripts/check_images.py data/manga109/Manga109_released_2026_05_21.zip
"""

import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from sfxread.coo import SPLITS, load_split
from sfxread.evaluate import DEFAULT_ROOT

with zipfile.ZipFile(Path(sys.argv[1])) as z:
    names = {tuple(n.split("/")[-3:]): n for n in z.namelist() if n.lower().endswith(".jpg")}
    print(f"{len(names)} images in the zip")
    for split in SPLITS:
        tally, resized = Counter(), defaultdict(Counter)
        for key, page in load_split(DEFAULT_ROOT, split).items():
            book, index = key.rsplit("_", 1)
            name = names.get(("images", book, f"{int(index):03}.jpg"))
            if name is None:
                tally["missing"] += 1
                continue
            with z.open(name) as f, Image.open(f) as img:  # reads the header only
                same = img.size == (page.width, page.height)
                tally["same size" if same else "different size"] += 1
                if not same:
                    resized[book][f"{page.width}x{page.height} -> {img.width}x{img.height}"] += 1
        print(f"{split:5} {dict(tally)} {({b: dict(c) for b, c in resized.items()}) or ''}")
