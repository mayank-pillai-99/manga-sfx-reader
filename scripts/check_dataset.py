"""Check the annotations against the counts printed in the COO paper (Table 1)."""

import sys
from collections import Counter
from pathlib import Path

from sfxread.coo import SPLITS, books, load_split

ROOT = Path(__file__).resolve().parent.parent / "data" / "coo"
PAPER = {  # volumes, images, regions, links
    "train": (89, 8763, 50064, 1923),
    "val": (10, 890, 4636, 161),
    "test": (10, 949, 6765, 177),
}

total = [0, 0, 0, 0]
ok = True
for split in SPLITS:
    pages = load_split(ROOT, split)
    links = [link for p in pages.values() for link in p.links]
    got = (len(books(ROOT, split)), len(pages), sum(len(p.regions) for p in pages.values()), len(links))
    total = [a + b for a, b in zip(total, got)]
    ok &= got == PAPER[split]
    print(f"{split:5} volumes, images, regions, links = {got}  paper {PAPER[split]}  {'ok' if got == PAPER[split] else 'MISMATCH'}")

    uses = Counter((p.key, r) for p in pages.values() for link in p.links for r in link)
    ids = {(p.key, r.id) for p in pages.values() for r in p.regions}
    print(f"      link sizes {dict(sorted(Counter(map(len, links)).items()))}; "
          f"regions in links {len(uses)}; in more than one link {sum(c > 1 for c in uses.values())}; "
          f"dangling link ids {sum(u not in ids for u in uses)}; "
          f"empty texts {sum(not r.text for p in pages.values() for r in p.regions)}; "
          f"padded texts {sum(r.text != r.text.strip() for p in pages.values() for r in p.regions)}")

paper_total = tuple(sum(c) for c in zip(*PAPER.values()))
print("total", tuple(total), "paper", paper_total)
sys.exit(0 if ok else 1)
