"""Shared by the scoring scripts: saved stage outputs, chained into words on the test split."""

import json
import random
from dataclasses import replace

from sfxread.coo import Region, load_split
from sfxread.evaluate import DEFAULT_ROOT, evaluate, prh

OUT = DEFAULT_ROOT.parent / "baseline" / "out"
truth = load_split(DEFAULT_ROOT, "test")


def load(name):
    pages = json.loads((OUT / f"test_{name}.json").read_text(encoding="utf-8"))["pages"]
    assert pages.keys() == truth.keys(), f"{name} does not cover the test split"
    return pages


def valid(links):
    """The linker can emit one-fragment, unknown or reused links. A chain has to drop those."""
    kept, used = [], set()
    for link in map(tuple, links):
        if len(link) > 1 and None not in link and len(set(link)) == len(link) and not used & set(link):
            kept.append(link)
            used |= set(link)
    return kept


def chained(detector, linked=True, reader="read"):
    """Every page as the detector, a reader (`read`: the authors', `mocr`: this repo's) and the authors' linker leave it."""
    found, texts = load(detector), load(f"{reader}_{detector}")
    links = load(f"link_{detector}_{reader}") if linked else {k: [] for k in truth}
    return {k: replace(truth[k], links=valid(links[k]),
                       regions=[Region(r["id"], [tuple(p) for p in r["polygon"]], texts[k][r["id"]]) for r in found[k]])
            for k in truth}


def page_counts(pred, metric="end_to_end"):
    per_page = [evaluate({k: truth[k]}, {k: pred[k]})[metric] for k in truth]
    return [(m["correct"], m["predicted"], m["truth"]) for m in per_page]


def interval(counts, other=None, n=1000):
    """95% bootstrap interval over pages: of the Hmean, or of its gain over `other` on the same pages."""
    rng, both = random.Random(0), list(zip(counts, other or counts))
    values = []
    for _ in range(n):
        mine, theirs = zip(*rng.choices(both, k=len(both)))
        value = prh(*map(sum, zip(*mine)))["H"]
        values.append(value - prh(*map(sum, zip(*theirs)))["H"] if other else value)
    values.sort()
    return [values[int(n * 0.025)], values[int(n * 0.975)]]
