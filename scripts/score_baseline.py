"""Score the authors' models alone and chained, from the outputs of baseline/run.py.

    python scripts/score_baseline.py          # writes results/baseline.json and prints it

Published scores are the single-model rows of the leaderboard in the COO GitHub README. The paper itself reports
averages of three trials, which are different numbers: 67.8, 81.0 and 72.7 (its Tables 2, 3 and 4).
"""

import json
from dataclasses import replace

from chain import OUT, interval, load, page_counts, truth, valid
from sfxread.coo import Region
from sfxread.evaluate import DEFAULT_ROOT, evaluate, match_by_id, match_by_iou, parse_predictions, prh, table

RESULTS = DEFAULT_ROOT.parents[1] / "results" / "baseline.json"
PUBLISHED = {"detection": 68.0, "recognition": 81.2, "link": 70.2}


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
    "chained_end_to_end_95": interval(page_counts(real)),
    "chained_link_95": interval(page_counts(real, "link")),
    "same_regions_read": same_regions,
    "link_by_input": {"true regions, true text": link_score(link_tt), "true regions, read text": link_score(link_tr),
                      "detected regions, read text": link_score(link_dr, matches)},
    "links_with_every_fragment_detected": sum(all(i in matches[k].values() for i in link) for k, link in true_links),
    "malformed_links_dropped": sum(len(v) for v in link_dr.values()) - sum(len(p["links"]) for p in chain.values()),
    "ladder": ladder,
    "without_linker": no_linker,
    "linker_effect": {"H": ladder["real detector, reader and linker"] - no_linker["H"], "95%": interval(page_counts(real), page_counts(unlinked)),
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
