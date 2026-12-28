"""Compare no linker, the rules in linker/rules.py, the authors' trained linker and perfect linking on the test split.

    python scripts/score_linkers.py          # writes results/linkers.json and prints a table

The rules use the settings chosen by linker/tune.py on validation. Intervals are 95%, resampling pages. `panels` adds
one more rule: both fragments must be in the same panel, using Manga109's own annotated panels, so it is the most a
real panel detector could give these rules.
"""

import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from shapely.geometry import box

from chain import OUT, chained, interval, load, page_counts, truth, valid
from score_chains import DETECTORS, READERS, label, perfect_links
from sfxread.coo import load_split
from sfxread.evaluate import DEFAULT_ROOT, _shape, evaluate, match_by_id, prh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linker"))
from rules import candidates, link, vocabulary  # noqa: E402

ROOT = DEFAULT_ROOT.parents[1]
RELEASE = "Manga109_released_2026_05_21"
SETTINGS = json.loads((ROOT / "linker" / "settings.json").read_text())


def panels(pages):
    archive, out = zipfile.ZipFile(DEFAULT_ROOT.parent / "manga109" / f"{RELEASE}.zip"), {}
    for book in {k.rsplit("_", 1)[0] for k in pages}:
        root = ET.fromstring(archive.read(f"{RELEASE}/annotations.v2020.12.18/{book}.xml"))
        for page in root.iter("page"):
            out[f"{book}_{page.get('index')}"] = [box(*(int(f.get(a)) for a in ("xmin", "ymin", "xmax", "ymax"))) for f in page.findall("frame")]
    return {k: out[k] for k in pages}


def home(region, frames):
    """The panel that holds most of a region, or None if it lies outside every panel."""
    shape = _shape(region.polygon)
    area, i = max(((shape.intersection(f).area, i) for i, f in enumerate(frames)), default=(0, None))
    return i if area > 0 else None


def with_rules(pages, settings, vocab, frames=None):
    out = {}
    for k, page in pages.items():
        pairs = candidates(page)
        if frames is not None:
            homes = {r.id: home(r, frames[k]) for r in page.regions}
            pairs = [p for p in pairs if homes[p[2].id] == homes[p[3].id]]
        out[k] = replace(page, links=link(pairs, vocab, **settings))
    return out


def study(chain):
    detector, reader = chain
    vocab, frames = vocabulary(load_split(DEFAULT_ROOT, "train")), panels(truth)
    bare = chained(detector, linked=False, reader=reader)
    ways = {"none": bare, "rules": with_rules(bare, SETTINGS["chain"], vocab), "rules + true panels": with_rules(bare, SETTINGS["chain"], vocab, frames),
            "authors": chained(detector, reader=reader), "perfect": perfect_links(bare)}
    counts, row = {n: page_counts(p) for n, p in ways.items()}, {}
    for name, pages in ways.items():
        s = evaluate(truth, pages)
        row[name] = {"end_to_end": s["end_to_end"], "95%": interval(counts[name]), "link": s["link"],
                     "gain_over_none": s["end_to_end"]["H"] - row["none"]["end_to_end"]["H"] if row else 0.0,
                     "gain_95%": interval(counts[name], counts["none"]) if row else None}
    row["rules_minus_authors_95%"] = interval(counts["rules"], counts["authors"])
    baseline = page_counts(chained("DBpp"))
    row["rules_minus_baseline"] = {"points": row["rules"]["end_to_end"]["H"] - prh(*map(sum, zip(*baseline)))["H"], "95%": interval(counts["rules"], baseline)}
    return row


def alone():
    """True regions, with true texts (how the COO paper scores a linker) and with each reader's texts."""
    vocab, frames, out = vocabulary(load_split(DEFAULT_ROOT, "train")), panels(truth), {}
    for texts, saved in (("true texts", None), ("authors' readings", "read_truth"), ("fine-tuned readings", "mocr_truth")):
        read = load(saved) if saved else None
        pages = {k: replace(p, links=[], regions=[replace(r, text=read[k][r.id]) if read else r for r in p.regions]) for k, p in truth.items()}
        ways = {"rules": with_rules(pages, SETTINGS["alone"], vocab), "rules + true panels": with_rules(pages, SETTINGS["alone"], vocab, frames)}
        file = {"true texts": "link_truth_truth", "authors' readings": "link_truth_read"}.get(texts)
        if file:
            links = load(file)
            ways["authors"] = {k: replace(p, links=valid(links[k])) for k, p in pages.items()}
        out[texts] = {n: evaluate(truth, p, match_by_id)["link"] for n, p in ways.items()}
    return out


def main():
    chains = [(d, r) for r in READERS for d in DETECTORS if (OUT / f"test_link_{d}_{r}.json").exists()]
    with ProcessPoolExecutor(8) as pool:
        single = pool.submit(alone)
        rows = {label(c): r for c, r in zip(chains, pool.map(study, chains))}
        result = {"settings": {k: SETTINGS[k] for k in ("chain", "alone")}, "alone": single.result(), "chains": rows}
    (ROOT / "results" / "linkers.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for texts, ways in result["alone"].items():
        print(f"true regions, {texts}: " + ", ".join(f"{n} P {v['P']:.1f} R {v['R']:.1f} H {v['H']:.2f}" for n, v in ways.items()))
    for name, row in rows.items():
        print(f"\n{name}")
        for way in ("none", "rules", "rules + true panels", "authors", "perfect"):
            r = row[way]
            print(f"  {way:<20} {r['end_to_end']['H']:.2f} {r['gain_over_none']:+.2f} {[round(x, 2) for x in r['gain_95%'] or []]}  "
                  f"words {r['end_to_end']['correct']} ({r['end_to_end']['correct'] - row['none']['end_to_end']['correct']:+d})  "
                  f"links right {r['link']['correct']} of {r['link']['predicted']}, H {r['link']['H']:.2f}")
        print(f"  rules against the authors' linker, 95%: {[round(x, 2) for x in row['rules_minus_authors_95%']]}")
        print(f"  with rules, against the baseline chain: {row['rules_minus_baseline']['points']:+.2f} {[round(x, 2) for x in row['rules_minus_baseline']['95%']]}")


if __name__ == "__main__":
    main()
