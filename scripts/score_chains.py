"""Score every detector and reader combination, chained with the authors' linker, and each reader alone.

    python scripts/score_chains.py          # writes results/chains.json and prints a table

The baseline is the authors' strongest released chain: DBNet++, their reader and their linker. Intervals are 95%,
resampling pages. A gain compares two chains on the same resampled pages.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from chain import OUT, chained, interval, load, page_counts, truth
from sfxread.coo import load_split
from sfxread.evaluate import DEFAULT_ROOT, evaluate, match_by_iou

RESULTS = DEFAULT_ROOT.parents[1] / "results" / "chains.json"
DETECTORS = {"DBpp": "DBNet++", "medium": "Mine, larger", "small": "Mine, first", "detected": "MTSv3"}
READERS = {"read": "authors' reader", "mocr": "fine-tuned manga-ocr"}
BASELINE = ("DBpp", "read")
ALONE = {"read_truth_label_rotation": "Authors' reader, using the length of the true text", "read_truth": "Authors' reader",
         "mocr0_truth": "manga-ocr as released", "mocr_truth": "manga-ocr fine-tuned here"}


def perfect_links(pred):
    """The same regions and texts, with every true link whose fragments were all detected."""
    pages = {}
    for k, page in pred.items():
        back = {t: d for d, t in match_by_iou(truth[k].regions, page.regions).items()}
        pages[k] = replace(page, links=[tuple(back[i] for i in link) for link in truth[k].links if all(i in back for i in link)])
    return pages


def study(chain):
    detector, reader = chain
    linked, unlinked = chained(detector, reader=reader), chained(detector, linked=False, reader=reader)
    counts = {"end_to_end": page_counts(linked), "detection": page_counts(linked, "detection"), "no_linker": page_counts(unlinked)}
    joined = perfect_links(unlinked)
    return counts, {
        "chained": evaluate(truth, linked), "no_linker": evaluate(truth, unlinked)["end_to_end"],
        "perfect_links": evaluate(truth, joined)["end_to_end"],
        "links_with_every_fragment_detected": sum(len(p.links) for p in joined.values()),
        "95%": {k: interval(v) for k, v in counts.items()},
    }


def label(chain):
    return f"{DETECTORS[chain[0]]} + {READERS[chain[1]]}"


def readers_alone():
    """Exact-match accuracy on all true regions, and separately on texts that do and do not occur in the training split."""
    seen = {r.text for p in load_split(DEFAULT_ROOT, "train").values() for r in p.regions}
    result, base = {}, None
    for name, title in ALONE.items():
        texts = load(name)
        right = {k: [(texts[k][r.id] == r.text, r.text in seen) for r in p.regions] for k, p in truth.items()}
        counts = [(sum(ok for ok, _ in page), len(page), len(page)) for page in right.values()]
        every = [x for page in right.values() for x in page]
        share = {s: [ok for ok, known in every if known == s] for s in (True, False)}
        result[title] = {
            "accuracy": 100 * sum(ok for ok, _ in every) / len(every), "95%": interval(counts), "regions": len(every),
            "texts_seen_in_training": {"accuracy": 100 * sum(share[True]) / len(share[True]), "regions": len(share[True])},
            "texts_not_seen_in_training": {"accuracy": 100 * sum(share[False]) / len(share[False]), "regions": len(share[False])},
        }
        if name == "read_truth":
            base = counts
        elif base:
            result[title]["gain_over_authors_reader_95%"] = interval(counts, base)
    return result


def main():
    chains = [(d, r) for r in READERS for d in DETECTORS if (OUT / f"test_link_{d}_{r}.json").exists()]
    with ProcessPoolExecutor(7) as pool:
        done = dict(zip(chains, pool.map(study, chains)))
    # Each gain changes one thing: everything against the baseline, a better reader behind one detector, or a better detector.
    pairs = [(c, BASELINE) for c in chains if c != BASELINE] + [((d, "mocr"), (d, "read")) for d in DETECTORS if d != "DBpp"] \
        + [(("medium", r), ("small", r)) for r in READERS] + [(("medium", "mocr"), ("DBpp", "mocr")), (("medium", "read"), ("detected", "read"))]
    gains = {}
    for a, b in pairs:
        if a in done and b in done:
            gains[f"{label(a)}, over {label(b)}"] = {
                k: {"gain": done[a][1]["chained"][k]["H"] - done[b][1]["chained"][k]["H"], "95%": interval(done[a][0][k], done[b][0][k])}
                for k in ("detection", "end_to_end")}
    result = {"baseline": label(BASELINE), "readers_alone": readers_alone(), "chains": {label(c): r for c, (_, r) in done.items()}, "gains": gains}
    RESULTS.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    for name, r in result["readers_alone"].items():
        print(f"{name}: {r['accuracy']:.2f} {[round(x, 2) for x in r['95%']]}, texts seen in training {r['texts_seen_in_training']}, "
              f"not seen {r['texts_not_seen_in_training']}, gain {[round(x, 2) for x in r.get('gain_over_authors_reader_95%', [])]}")
    for name, r in result["chains"].items():
        d, e, n, c = r["chained"]["detection"], r["chained"]["end_to_end"], r["no_linker"], r["chained"]
        print(f"\n{name}")
        print(f"  detection    P {d['P']:.2f}  R {d['R']:.2f}  H {d['H']:.2f}   95% {[round(x, 2) for x in r['95%']['detection']]}")
        print(f"  reading      {c['recognition']['accuracy']:.2f} on the {c['recognition']['matched']} regions it found")
        print(f"  end to end   P {e['P']:.2f}  R {e['R']:.2f}  H {e['H']:.2f}   95% {[round(x, 2) for x in r['95%']['end_to_end']]}, {e['correct']} words right")
        print(f"  no linker    H {n['H']:.2f}, {n['correct']} words right")
        print(f"  true links   H {r['perfect_links']['H']:.2f}, {r['perfect_links']['correct']} words right, {r['links_with_every_fragment_detected']} links possible")
        print(f"  link Hmean   {c['link']['H']:.2f}; words lost {c['word_losses']}")
    print()
    for name, g in gains.items():
        print(f"{name}: " + ", ".join(f"{k} {v['gain']:+.2f} {[round(x, 2) for x in v['95%']]}" for k, v in g.items()))


if __name__ == "__main__":
    main()
