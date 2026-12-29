"""Collect every number the results page shows into web/app/results/data.json. The page itself contains no numbers.

    python scripts/make_results.py
"""

import json
import random
import sys
from dataclasses import replace

from chain import load, truth, valid
from score_linkers import ROOT, SETTINGS, with_rules
from sfxread.coo import load_split
from sfxread.evaluate import DEFAULT_ROOT, evaluate, match_by_id, prh

sys.path.insert(0, str(ROOT / "linker"))
from rules import vocabulary  # noqa: E402


def saved(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def linkers_alone():
    """Link Hmean on true regions and texts, with 95% intervals that resample pages, as everywhere else."""
    bare = {k: replace(p, links=[]) for k, p in truth.items()}
    links = load("link_truth_truth")
    ways = [{k: replace(p, links=valid(links[k])) for k, p in truth.items()},
            with_rules(bare, SETTINGS["alone"], vocabulary(load_split(DEFAULT_ROOT, "train")))]
    counts = []
    for pages in ways:
        per_page = [evaluate({k: truth[k]}, {k: pages[k]}, match_by_id)["link"] for k in truth]
        counts.append([(m["correct"], m["predicted"], m["truth"]) for m in per_page])
    both, rng, values = list(zip(*counts)), random.Random(0), []
    total = lambda rows: prh(*map(sum, zip(*rows)))["H"]  # noqa: E731
    for _ in range(1000):
        a, m = map(total, zip(*rng.choices(both, k=len(both))))
        values.append((a, m, m - a))
    a, m = map(total, counts)
    ranges = [[v[25], v[975]] for v in (sorted(c) for c in zip(*values))]
    return [{"value": v, "95%": r} for v, r in zip((a, m, m - a), ranges)]


def main():
    chains, linkers, clean, slopes, errors = (saved(n) for n in ("chains", "linkers", "contamination", "sensitivity", "errors"))
    base, tuned, larger = "DBNet++ + authors' reader", "DBNet++ + fine-tuned manga-ocr", "Mine, larger + fine-tuned manga-ocr"
    unseen, e2e = clean["reader_alone"]["volumes manga-ocr never saw"], clean["end_to_end"]["DBpp, volumes manga-ocr never saw"]
    over = lambda chain, metric: chains["gains"].get(f"{chain}, over {base}", {}).get(metric)  # noqa: E731
    readers = chains["readers_alone"]
    gain = readers["manga-ocr fine-tuned here"]

    def row(name, detector, reader, linker, chain):
        c = chains["chains"][chain]
        return {"name": name, "detector": detector, "reader": reader, "linker": linker, "detection": c["chained"]["detection"]["H"],
                "reading": c["chained"]["recognition"]["accuracy"], "end_to_end": c["chained"]["end_to_end"]["H"],
                "95%": c["95%"]["end_to_end"], "right": c["chained"]["end_to_end"]["correct"], "gain": over(chain, "end_to_end")}

    rules = linkers["chains"][larger]["rules"]
    minus = linkers["chains"][larger]["rules_minus_baseline"]
    all_mine = {**row("All mine", "mine", "mine", "my rules", larger), "end_to_end": rules["end_to_end"]["H"], "95%": rules["95%"],
                "right": rules["end_to_end"]["correct"], "gain": {"gain": minus["points"], "95%": minus["95%"]}}
    detection = chains["chains"]
    data = {
        "words": errors["stages"]["All mine"]["words"], "pages": len(truth), "links": linkers["alone"]["true texts"]["authors"]["truth"],
        "regions": sum(len(p.regions) for p in truth.values()),
        "finding": {
            "reader_alone": {"from": unseen["authors' reader"]["accuracy"], "to": unseen["manga-ocr fine-tuned"]["accuracy"], **unseen["gain"]},
            "reader_end_to_end": {"from": e2e["authors' reader"], "to": e2e["manga-ocr fine-tuned"], **e2e["gain"]},
            "linker_end_to_end": {"points": linkers["chains"][tuned]["authors"]["end_to_end"]["H"] - linkers["chains"][tuned]["rules"]["end_to_end"]["H"],
                                  "95%": [-x for x in reversed(linkers["chains"][tuned]["rules_minus_authors_95%"])]},
        },
        "stages": [
            {"stage": "Detection", "metric": "Hmean", "authors": {"value": detection[base]["chained"]["detection"]["H"], "95%": detection[base]["95%"]["detection"]},
             "mine": {"value": detection[larger]["chained"]["detection"]["H"], "95%": detection[larger]["95%"]["detection"]},
             "gain": {"value": over(larger, "detection")["gain"], "95%": over(larger, "detection")["95%"]}},
            {"stage": "Reading", "metric": "accuracy on true regions", "authors": {"value": readers["Authors' reader"]["accuracy"], "95%": readers["Authors' reader"]["95%"]},
             "mine": {"value": gain["accuracy"], "95%": gain["95%"]},
             "gain": {"value": gain["accuracy"] - readers["Authors' reader"]["accuracy"], "95%": gain["gain_over_authors_reader_95%"]}},
            {"stage": "Linking", "metric": "Hmean on true regions and texts", **dict(zip(("authors", "mine", "gain"), linkers_alone()))},
        ],
        "chains": [row("Baseline", "authors'", "authors'", "authors'", base), row("With my reader", "authors'", "mine", "authors'", tuned),
                   row("With my detector and reader", "mine", "mine", "authors'", larger), all_mine],
        "slopes": {k: {"value": v["worth_of_one_point"], "95%": v["95%"]} for k, v in slopes["chains"][base].items() if k in ("detection", "reading", "linking", "link")},
        "released": readers["manga-ocr as released"]["accuracy"],
        "errors": errors, "dropped": saved("dropped"), "unfamiliar": saved("unfamiliar"), "latency": saved("latency"),
    }
    out = ROOT / "web" / "app" / "results" / "data.json"
    out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: data[k] for k in ("finding", "stages", "chains", "slopes")}, indent=1))


if __name__ == "__main__":
    main()
