"""Compare detectors alone and in the same chain: the authors' reader and linker behind each of them.

    python scripts/score_detectors.py          # writes results/detectors.json and prints a table

`detected` is MTSv3, the Phase 2 baseline. Intervals are 95%, resampling pages. A gain is against that baseline on
the same pages.
"""

import json
from dataclasses import replace

from chain import OUT, chained, interval, page_counts, truth
from sfxread.evaluate import DEFAULT_ROOT, evaluate, match_by_iou

RESULTS = DEFAULT_ROOT.parents[1] / "results" / "detectors.json"
NAMES = {"detected": "MTSv3 (Phase 2 baseline)", "DBpp": "DBNet++ (authors' leaderboard)", "small": "Small detector (this repo)"}


def perfect_links(pred):
    """The same regions and texts, with every true link whose fragments were all detected."""
    pages = {}
    for k, page in pred.items():
        back = {t: d for d, t in match_by_iou(truth[k].regions, page.regions).items()}
        pages[k] = replace(page, links=[tuple(back[i] for i in link) for link in truth[k].links if all(i in back for i in link)])
    return pages


result, base = {}, {}
for name, label in NAMES.items():
    if not (OUT / f"test_link_{name}_read.json").exists():
        print(f"{label}: not run yet")
        continue
    linked, unlinked = chained(name), chained(name, linked=False)
    counts = {"end_to_end": page_counts(linked), "detection": page_counts(linked, "detection"),
              "no_linker": page_counts(unlinked)}
    base = base or counts
    scores = evaluate(truth, linked)
    result[name] = {
        "label": label, "chained": scores, "no_linker": evaluate(truth, unlinked)["end_to_end"],
        "perfect_links": evaluate(truth, perfect_links(unlinked))["end_to_end"],
        "links_with_every_fragment_detected": sum(len(p.links) for p in perfect_links(unlinked).values()),
        "95%": {k: interval(v) for k, v in counts.items()},
        "gain_95%": {k: interval(v, base[k]) for k, v in counts.items()} if name != "detected" else None,
    }

    result[name]["counts"] = counts

if {"small", "DBpp"} <= result.keys():
    result["small"]["end_to_end_gain_over_DBpp_95%"] = interval(result["small"]["counts"]["end_to_end"], result["DBpp"]["counts"]["end_to_end"])
for r in result.values():
    del r["counts"]
RESULTS.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
for r in result.values():
    d, e, n = r["chained"]["detection"], r["chained"]["end_to_end"], r["no_linker"]
    print(f"\n{r['label']}")
    print(f"  detection    P {d['P']:.2f}  R {d['R']:.2f}  H {d['H']:.2f}   95% {[round(x, 2) for x in r['95%']['detection']]}")
    print(f"  reading      {r['chained']['recognition']['accuracy']:.2f} on the regions it found")
    print(f"  end to end   P {e['P']:.2f}  R {e['R']:.2f}  H {e['H']:.2f}   95% {[round(x, 2) for x in r['95%']['end_to_end']]}, {e['correct']} words right")
    print(f"  no linker    H {n['H']:.2f}, {n['correct']} words right")
    print(f"  true links   H {r['perfect_links']['H']:.2f}, {r['perfect_links']['correct']} words right, {r['links_with_every_fragment_detected']} links possible")
    print(f"  words lost   {r['chained']['word_losses']}")
    if r["gain_95%"]:
        print("  gain, 95%    " + ", ".join(f"{k} {[round(x, 2) for x in v]}" for k, v in r["gain_95%"].items()))
