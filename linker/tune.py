"""Choose the linking rules on the validation pages, behind this repo's own detector and reader.

    python linker/tune.py          # writes linker/settings.json

Two choices are made: the setting with the best end-to-end Hmean on real output, and the setting with the best link
Hmean on true regions and texts, which is how the COO paper scores a linker. The test split is never read here.
"""

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from rules import candidates, link, vocabulary
from sfxread.coo import Region, load_split
from sfxread.evaluate import DEFAULT_ROOT, evaluate, match_by_id, match_by_iou, words

OUT = DEFAULT_ROOT.parent / "baseline" / "out"
SETTINGS = Path(__file__).with_name("settings.json")
GRID = [dict(zip(("gap", "ratio", "text", "known", "whole"), v)) for v in itertools.product(
    (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0), (1.5, 2, 3, 5, 10), ("none", "tail", "word", "either", "both"), (1, 2, 5, 10), (None, 1, 2, 5, 20))
    if v[2] not in ("none", "tail") or v[3] == 1]


def val_pages():
    truth = load_split(DEFAULT_ROOT, "val")
    found = json.loads((OUT / "val_medium.json").read_text())["pages"]
    texts = json.loads((OUT / "val_mocr_medium.json").read_text())["pages"]
    real = {k: replace(p, links=[], regions=[Region(r["id"], [tuple(q) for q in r["polygon"]], texts[k][r["id"]]) for r in found[k]])
            for k, p in truth.items()}
    return truth, real


def setup():
    global TRUTH, VOCAB, SOURCES
    TRUTH, real = val_pages()
    VOCAB = vocabulary(load_split(DEFAULT_ROOT, "train"))
    SOURCES = {}
    for name, pages, match in (("real", real, match_by_iou), ("true", TRUTH, match_by_id)):
        SOURCES[name] = [(TRUTH[k], p, match(TRUTH[k].regions, p.regions), candidates(p)) for k, p in pages.items()]


def score(setting):
    """End-to-end and link Hmean, with the region matching done only once."""
    row = {"settings": setting}
    for name, pages in SOURCES.items():
        right = made = true = good = output = want = 0
        for truth, page, match, pairs in pages:
            links = link(pairs, VOCAB, **setting)
            back = [tuple(match.get(i) for i in x) for x in links]
            right += sum(x in set(truth.links) for x in back)
            made, true = made + len(links), true + len(truth.links)
            answer, mine = dict(words(truth.regions, truth.links)), words(page.regions, links)
            good += len({t for ids, text in mine if answer.get(t := tuple(match.get(i) for i in ids)) == text})
            output, want = output + len(mine), want + len(answer)
        row[name] = {"link": 200 * right / (made + true), "right": right, "made": made, "true": true,
                     "end_to_end": 200 * good / (output + want), "words_right": good}
    return row


def main():
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 9, initializer=setup) as pool:
        rows = list(pool.map(score, GRID, chunksize=16))
    truth, real = val_pages()
    none = {"real": evaluate(truth, real)["end_to_end"], "true": evaluate(truth, {k: replace(p, links=[]) for k, p in truth.items()}, match_by_id)["end_to_end"]}
    print("no linker:", {k: (round(v["H"], 2), v["correct"]) for k, v in none.items()})
    best = {"chain": max(rows, key=lambda r: r["real"]["end_to_end"]), "alone": max(rows, key=lambda r: r["true"]["link"])}
    for name, row in best.items():
        print(name, json.dumps(row))
    for text in ("none", "tail", "word", "either", "both"):
        some = [r for r in rows if r["settings"]["text"] == text]
        a, b = max(some, key=lambda r: r["real"]["end_to_end"]), max(some, key=lambda r: r["true"]["link"])
        print(f"{text:<7} best chain {a['real']['end_to_end']:.2f} ({a['real']['words_right']} words)   best link Hmean on true regions {b['true']['link']:.2f}")
    SETTINGS.write_text(json.dumps({**{k: v["settings"] for k, v in best.items()}, "val": best}, indent=2) + "\n")


if __name__ == "__main__":
    main()
