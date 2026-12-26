"""Score the authors' models alone and chained, from the outputs of baseline/run.py.

    python scripts/score_baseline.py          # writes results/baseline.json and prints it

Published scores are the single-model rows of the leaderboard in the COO README.
"""

import json
import random
from dataclasses import replace

from sfxread.coo import Region, load_split
from sfxread.evaluate import DEFAULT_ROOT, evaluate, match_by_id, match_by_iou, parse_predictions, prh, table

OUT = DEFAULT_ROOT.parent / "baseline" / "out"
RESULTS = DEFAULT_ROOT.parents[1] / "results" / "baseline.json"
PUBLISHED = {"detection": 68.0, "recognition": 81.2, "link": 70.2}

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


def link_score(raw, matches=None):
    """Every emitted link counts as a prediction, malformed ones too. A repeated correct link is correct once."""
    correct = predicted = 0
    for key, links in raw.items():
        same = matches[key] if matches else {r.id: r.id for r in truth[key].regions}
        mapped = {tuple(same.get(i) for i in link) for link in links}
        correct += len(mapped & set(truth[key].links))
        predicted += len(links)
    return prh(correct, predicted, sum(len(p.links) for p in truth.values()))


def link_score_authors(raw):
    """Their COO_PRHmean: a repeated correct link is correct each time, and recall is TP / (TP + FN)."""
    tp = fp = fn = 0
    for key, links in raw.items():
        links = [tuple(link) for link in links]
        tp += sum(link in truth[key].links for link in links)
        fp += sum(link not in truth[key].links for link in links)
        fn += sum(link not in links for link in truth[key].links)
    return prh(tp, tp + fp, tp + fn)


def with_text(regions, texts):
    return [replace(r, text=texts.get(r.id, "")) for r in regions]


def interval(pred, pick, n=1000):
    """95% bootstrap interval over pages."""
    rng = random.Random(0)
    per_page = [pick(evaluate({k: truth[k]}, {k: pred[k]})) for k in truth]
    counts = [(m["correct"], m["predicted"], m["truth"]) for m in per_page]
    scores = sorted(prh(*map(sum, zip(*rng.choices(counts, k=len(counts)))))["H"] for _ in range(n))
    return [scores[int(n * 0.025)], scores[int(n * 0.975)]]


read_truth, read_detected = load("read_truth"), load("read_detected")
link_tt, link_tr, link_dr = load("link_truth_truth"), load("link_truth_read"), load("link_detected_read")
found = {k: [Region(r["id"], [tuple(p) for p in r["polygon"]], "") for r in v] for k, v in load("detected").items()}
matches = {k: match_by_iou(truth[k].regions, found[k]) for k in truth}


def page(key, regions, links):
    return replace(truth[key], regions=regions, links=links)


# The chain, saved in the predictions format so that sfxread-eval can score it on its own.
chain = {k: {"regions": [{"id": r.id, "polygon": r.polygon, "text": read_detected[k][r.id]} for r in found[k]],
             "links": valid(link_dr[k])} for k in truth}
(OUT / "test_chain.json").write_text(json.dumps(chain, ensure_ascii=False), encoding="utf-8")
real = parse_predictions(chain, truth)
full = evaluate(truth, real)

# Each stage alone, given the truth from the others, as in the paper.
alone_read = evaluate(truth, {k: page(k, with_text(p.regions, read_truth[k]), p.links) for k, p in truth.items()}, match_by_id)
# The authors' test loader turns a tall crop by 90 degrees when its TRUE text has 3 or more characters.
# That is needed to compare with their published score, but no real system can do it, so the chain does not.
hinted = load("read_truth_label_rotation")
alone_hinted = evaluate(truth, {k: page(k, with_text(p.regions, hinted[k]), p.links) for k, p in truth.items()}, match_by_id)
alone = {"detection": full["detection"], "recognition": alone_read["recognition"], "link": link_score(link_tt),
         "recognition_with_label_hint": alone_hinted["recognition"], "link_authors_counting": link_score_authors(link_tt)}

# Reading on the same regions, cropped from the true polygon and from the detected one.
pairs = [(k, d, t) for k, m in matches.items() for d, t in m.items()]
text = {(k, r.id): r.text for k, p in truth.items() for r in p.regions}
same_regions = {
    "regions": len(pairs),
    "true crop": 100 * sum(read_truth[k][t] == text[k, t] for k, d, t in pairs) / len(pairs),
    "detected crop": 100 * sum(read_detected[k][d] == text[k, t] for k, d, t in pairs) / len(pairs),
}

# Replace perfect stages by real ones, one at a time.
def perfect_after_detection(k):
    back = {t: d for d, t in matches[k].items()}
    links = [tuple(back[i] for i in link) for link in truth[k].links if all(i in back for i in link)]
    texts = {d: text[k, t] for d, t in matches[k].items()}
    return texts, links


ladder = {"perfect": 100.0}
steps = {k: perfect_after_detection(k) for k in truth}
ladder["real detector"] = evaluate(truth, {k: page(k, with_text(found[k], steps[k][0]), steps[k][1]) for k in truth})["end_to_end"]["H"]
ladder["real detector and reader"] = evaluate(
    truth, {k: page(k, with_text(found[k], read_detected[k]), steps[k][1]) for k in truth})["end_to_end"]["H"]
ladder["real detector, reader and linker"] = full["end_to_end"]["H"]
unlinked = {k: page(k, with_text(found[k], read_detected[k]), []) for k in truth}
no_linker = evaluate(truth, unlinked)["end_to_end"]
ladder["(real detector and reader, no linker)"] = no_linker["H"]

# Is the linker's effect real? Resample pages, scoring the same pages with and without it.
def end_to_end_counts(pred):
    per_page = [evaluate({k: truth[k]}, {k: pred[k]})["end_to_end"] for k in truth]
    return [(m["correct"], m["predicted"], m["truth"]) for m in per_page]


both, rng = list(zip(end_to_end_counts(real), end_to_end_counts(unlinked))), random.Random(0)
deltas = []
for _ in range(1000):
    a, b = zip(*rng.choices(both, k=len(both)))
    deltas.append(prh(*map(sum, zip(*a)))["H"] - prh(*map(sum, zip(*b)))["H"])
deltas.sort()

# What the chained linker joins. A detected region that matches no true region is a false positive.
joins = {"correct": 0, "real regions, wrong link": 0, "includes a false positive": 0}
for k in truth:
    for link in chain[k]["links"]:
        true_ids = tuple(matches[k].get(i) for i in link)
        joins["correct" if true_ids in truth[k].links else
              "includes a false positive" if None in true_ids else "real regions, wrong link"] += 1

true_links = [(k, link) for k, p in truth.items() for link in p.links]
result = {
    "split": "test", "pages": len(truth), "published": PUBLISHED, "alone": alone, "chained": full,
    "chained_end_to_end_95": interval(real, lambda r: r["end_to_end"]),
    "chained_link_95": interval(real, lambda r: r["link"]),
    "same_regions_read": same_regions,
    "link_by_input": {"true regions, true text": link_score(link_tt), "true regions, read text": link_score(link_tr),
                      "detected regions, read text": link_score(link_dr, matches)},
    "links_with_every_fragment_detected": sum(all(i in matches[k].values() for i in link) for k, link in true_links),
    "malformed_links_dropped": sum(len(v) for v in link_dr.values()) - sum(len(p["links"]) for p in chain.values()),
    "ladder": ladder,
    "without_linker": no_linker,
    "linker_effect": {"H": ladder["real detector, reader and linker"] - no_linker["H"], "95%": [deltas[25], deltas[975]],
                      "correct words": full["end_to_end"]["correct"] - no_linker["correct"],
                      "predicted words": full["end_to_end"]["predicted"] - no_linker["predicted"]},
    "chained_links_made": joins,
}
RESULTS.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

print("stage alone     ours   published")
for stage, key in (("detection", "H"), ("recognition", "accuracy"), ("link", "H")):
    print(f"{stage:<13}{alone[stage][key]:7.2f}{PUBLISHED[stage]:10.1f}")
print(f"recognition with the authors' label hint {alone['recognition_with_label_hint']['accuracy']:.2f}")
print(f"link with the authors' counting {alone['link_authors_counting']['H']:.2f}")
print("\nchained\n" + table(full))
print(json.dumps({k: v for k, v in result.items() if k not in ("alone", "chained", "published")}, indent=2, ensure_ascii=False))
