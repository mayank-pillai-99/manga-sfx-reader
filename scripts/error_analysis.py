"""Where the words are lost: by stage, by size of the lettering, and by what the reader confuses. Writes results/errors.json.

    python scripts/error_analysis.py
"""

import json
import math
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from chain import chained, load, truth
from score_linkers import SETTINGS, with_rules
from sfxread.coo import load_split
from sfxread.evaluate import DEFAULT_ROOT, _shape, evaluate, match_by_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linker"))
from rules import vocabulary  # noqa: E402

SIZES = [(0, 30), (30, 60), (60, 100), (100, 200), (200, math.inf)]  # pixels: the square root of a region's area


def stages():
    vocab = vocabulary(load_split(DEFAULT_ROOT, "train"))
    chains = {
        "Authors' models": chained("DBpp"),
        "Authors' detector and linker, my reader": chained("DBpp", reader="mocr"),
        "All mine": with_rules(chained("medium", linked=False, reader="mocr"), SETTINGS["chain"], vocab),
    }
    out = {}
    for name, pages in chains.items():
        r = evaluate(truth, pages)
        out[name] = {"lost": r["word_losses"], "right": r["end_to_end"]["correct"], "words": r["end_to_end"]["truth"], "end_to_end": r["end_to_end"]["H"]}
    return out


def sizes():
    rows = [{"from": a, "to": None if b == math.inf else b, "regions": 0, "DBNet++": 0, "mine": 0} for a, b in SIZES]
    found = {n: chained(d, linked=False) for n, d in (("DBNet++", "DBpp"), ("mine", "medium"))}
    for key, page in truth.items():
        hit = {n: set(match_by_iou(page.regions, pages[key].regions).values()) for n, pages in found.items()}
        for r in page.regions:
            side = math.sqrt(_shape(r.polygon).area)
            row = next(x for x, (a, b) in zip(rows, SIZES) if a <= side < b)
            row["regions"] += 1
            for n in hit:
                row[n] += r.id in hit[n]
    return rows


def reading():
    """My reader on every true region: what it swaps, drops and adds, and how length matters."""
    read, swaps, kinds, length = load("mocr_truth"), Counter(), Counter(), {}
    for key, page in truth.items():
        for r in page.regions:
            text = read[key][r.id]
            group = length.setdefault(min(len(r.text), 6), [0, 0])
            group[1] += 1
            if text == r.text:
                group[0] += 1
                continue
            edits = [e for e in SequenceMatcher(None, r.text, text, autojunk=False).get_opcodes() if e[0] != "equal"]
            kinds["one character swapped" if len(edits) == 1 and edits[0][0] == "replace" and edits[0][2] - edits[0][1] == edits[0][4] - edits[0][3] == 1
                  else "only characters missing" if all(e[0] == "delete" for e in edits)
                  else "only characters added" if all(e[0] == "insert" for e in edits) else "several mistakes"] += 1
            for op, a, b, c, d in edits:
                if op == "replace" and b - a == d - c:
                    swaps.update(zip(r.text[a:b], text[c:d]))
    return {"wrong": sum(kinds.values()), "kinds": dict(kinds.most_common()), "swaps": [[a, b, n] for (a, b), n in swaps.most_common(8)],
            "by_length": [{"characters": k if k < 6 else "6 or more", "right": v[0], "regions": v[1]} for k, v in sorted(length.items())]}


if __name__ == "__main__":
    result = {"stages": stages(), "detection_by_size": sizes(), "reading": reading()}
    (DEFAULT_ROOT.parents[1] / "results" / "errors.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False, indent=1))
