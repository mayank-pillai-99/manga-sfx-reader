"""How much end-to-end accuracy is one point of each stage worth?

    python scripts/sensitivity.py          # writes results/sensitivity.json and prints a table

For each chain, one stage at a time is made slightly better: a random tenth of its errors on the test split is fixed,
the other stages keep their real behaviour, and both the stage's own score and the end-to-end score are measured
again. Their ratio is what one point is worth. Fixing every error gives the most that stage could add.

- Detection: a missed region appears with its true polygon and whatever the reader makes of it (its real reading of the
  true crop); a false region disappears. `recall` and `precision` do only one of the two.
- Reading: a misread text on a found region becomes the true text.
- Linking: a wrong link disappears; a true link whose fragments were all found appears.

The last part tests the slopes against real swaps: the gain predicted from one stage's change and its slope, next to
the gain measured when a real, better model replaced that stage.

The linker is not rerun after a change, so new regions are never joined. Each figure averages 20 random draws, with a
95% interval that resamples pages.
"""

import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from chain import OUT, chained, load, truth
from sfxread.coo import Region
from sfxread.evaluate import DEFAULT_ROOT, evaluate, match_by_iou

RESULTS = DEFAULT_ROOT.parents[1] / "results" / "sensitivity.json"
DETECTORS = {"DBpp": "DBNet++", "medium": "Mine, larger", "small": "Mine, first", "detected": "MTSv3"}
READERS = {"read": "authors' reader", "mocr": "fine-tuned manga-ocr"}
METRIC = {"detection": "detection", "recall": "detection", "precision": "detection", "reading": "recognition", "linking": "link"}
SWAPS = [((d, "read"), (d, "mocr"), "reading") for d in DETECTORS] \
    + [((a, r), (b, r), "detection") for r in READERS for a, b in (("small", "medium"), ("medium", "DBpp"), ("small", "DBpp"))]
SHARE, DRAWS = 0.1, 20


def improve(key, page, stage, share, rng, read_truth):
    """The page with about `share` of this stage's errors fixed."""
    true = truth[key]
    match = match_by_iou(true.regions, page.regions)
    texts = {r.id: r.text for r in true.regions}
    regions, links = page.regions, page.links
    if stage in ("detection", "precision"):
        gone = {r.id for r in regions if r.id not in match and rng.random() < share}
        regions = [r for r in regions if r.id not in gone]
        links = [link for link in links if not gone & set(link)]
    if stage in ("detection", "recall"):
        found = set(match.values())
        regions = regions + [Region(f"+{r.id}", r.polygon, read_truth[key][r.id])
                             for r in true.regions if r.id not in found and rng.random() < share]
    if stage == "reading":
        regions = [replace(r, text=texts[match[r.id]]) if r.id in match and r.text != texts[match[r.id]] and rng.random() < share
                   else r for r in regions]
    if stage == "linking":
        back = {t: d for d, t in match.items()}
        right = [tuple(back[i] for i in link) for link in true.links if all(i in back for i in link)]
        links = [link for link in links if link in right or rng.random() >= share]
        for link in right:
            if link not in links and rng.random() < share:
                links = [other for other in links if not set(link) & set(other)] + [link]
    return replace(page, regions=regions, links=links)


def counts(pages, metric):
    """Per page: (correct, predicted, truth), or (correct, matched) for reading."""
    rows = []
    for key in truth:
        scores = evaluate({key: truth[key]}, {key: pages[key]})
        rows.append([[scores[m][c] for c in (("correct", "matched", "matched") if m == "recognition" else ("correct", "predicted", "truth"))]
                     for m in (metric, "end_to_end")])
    return np.array(rows, float)


def score(total):
    """Hmean x 100 from summed (correct, predicted, truth). With both denominators equal it is plain accuracy."""
    return 200 * total[..., 0] / np.maximum(total[..., 1] + total[..., 2], 1)


def study(job):
    detector, reader, stage = job
    pages, read_truth, metric = chained(detector, reader=reader), load(f"{reader}_truth"), METRIC[stage]
    before = counts(pages, metric)
    after = np.mean([counts({k: improve(k, p, stage, SHARE, random.Random(f"{draw}{k}"), read_truth) for k, p in pages.items()}, metric)
                     for draw in range(DRAWS)], 0)
    perfect = counts({k: improve(k, p, stage, 1.0, random.Random(0), read_truth) for k, p in pages.items()}, metric)

    def worth(weights):
        a, b = (score(np.einsum("p,pmc->mc", weights, x)) for x in (before, after))
        return (b[1] - a[1]) / (b[0] - a[0])

    rng, everyone = np.random.default_rng(0), np.ones(len(before))
    spread = np.percentile([worth(np.bincount(rng.integers(0, len(before), len(before)), minlength=len(before))) for _ in range(1000)], [2.5, 97.5])
    now, best = score(before.sum(0)), score(perfect.sum(0))
    return job, {"stage_now": now[0], "end_to_end_now": now[1], "worth_of_one_point": worth(everyone), "95%": spread.tolist(),
                 "stage_if_perfect": best[0], "end_to_end_if_perfect": best[1]}


def main():
    jobs = [(d, r, s) for d in DETECTORS for r in READERS for s in METRIC
            if (OUT / f"test_link_{d}_{r}.json").exists() and (OUT / f"test_{r}_truth.json").exists()]
    result = {}
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        for (d, r, s), row in pool.map(study, jobs):
            result.setdefault(f"{DETECTORS[d]} + {READERS[r]}", {})[s] = row
    swaps = []
    for a, b, stage in SWAPS:
        old, new = (result.get(f"{DETECTORS[d]} + {READERS[r]}") for d, r in (a, b))
        if old and new:
            change = {s: new[s]["stage_now"] - old[s]["stage_now"] for s in ("detection", "reading")}
            worth = {s: change[s] * old[s]["worth_of_one_point"] for s in change}
            swaps.append({"from": f"{DETECTORS[a[0]]} + {READERS[a[1]]}", "to": f"{DETECTORS[b[0]]} + {READERS[b[1]]}", "changed": stage,
                          "stage_change": change, "predicted": worth[stage], "predicted_from_both_stages": sum(worth.values()),
                          "measured": new[stage]["end_to_end_now"] - old[stage]["end_to_end_now"]})
    RESULTS.write_text(json.dumps({"chains": result, "real_swaps": swaps}, indent=2, ensure_ascii=False) + "\n")
    for name, rows in result.items():
        print(f"\n{name}: end to end {rows['detection']['end_to_end_now']:.2f}")
        for s, r in rows.items():
            print(f"  {s:<10} now {r['stage_now']:6.2f}   one point is worth {r['worth_of_one_point']:.3f} [{r['95%'][0]:.3f}, {r['95%'][1]:.3f}]"
                  f"   perfect ({r['stage_if_perfect']:.1f}) gives {r['end_to_end_if_perfect']:.2f}, +{r['end_to_end_if_perfect'] - r['end_to_end_now']:.2f}")
    print()
    for w in swaps:
        print(f"{w['from']} -> {w['to']}: detection {w['stage_change']['detection']:+.2f}, reading {w['stage_change']['reading']:+.2f}; "
              f"predicted {w['predicted']:+.2f} ({w['predicted_from_both_stages']:+.2f} from both), measured {w['measured']:+.2f}")


if __name__ == "__main__":
    main()
