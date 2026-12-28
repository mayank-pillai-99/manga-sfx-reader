"""Does the fine-tuned reader's gain come from test volumes that manga-ocr had already seen?

    python scripts/check_contamination.py          # writes results/contamination.json; needs the Manga109 zip

manga-ocr's training code reads the text boxes of the 2021-02-28 release of Manga109-s, 90% of them drawn at random
from all 87 volumes (github.com/kha-white/manga-ocr, manga_ocr_dev/data/process_manga109s.py). The dataset's own site
flags those 87 volumes (manga109.github.io/manga109-project-website, Explore page, read on 2026-12-28). Six of the ten
test volumes are among them.

COO labels were not in that data, but some sound effects also carry a Manga109 text box. Those regions are counted
separately: manga-ocr may have been trained on that very drawing.
"""

import json
import xml.etree.ElementTree as ET
import zipfile

from shapely.geometry import box

from chain import chained, interval, load, page_counts, truth
from sfxread.evaluate import DEFAULT_ROOT, _shape, prh

RESULTS = DEFAULT_ROOT.parents[1] / "results" / "contamination.json"
RELEASE = "Manga109_released_2026_05_21"
SEEN = {"LoveHina_vol14", "SaladDays_vol18", "ParaisoRoad", "MAD_STONE", "MukoukizuNoChonbo", "SyabondamaKieta"}
UNSEEN = {"MoeruOnisan_vol19", "HighschoolKimengumi_vol20", "ShimatteIkouze_vol26", "TotteokiNoABC"}
READERS = {"read": "authors' reader", "mocr0": "manga-ocr as released", "mocr": "manga-ocr fine-tuned"}


def volume(key):
    return key.rsplit("_", 1)[0]


def boxed():
    """Test regions of the seen volumes that touch any Manga109 text box over more than a tenth of their area."""
    archive, found = zipfile.ZipFile(DEFAULT_ROOT.parent / "manga109" / f"{RELEASE}.zip"), set()
    for name in SEEN:
        root = ET.fromstring(archive.read(f"{RELEASE}/annotations.v2020.12.18/{name}.xml"))
        boxes = {int(p.get("index")): [box(*(int(t.get(a)) for a in ("xmin", "ymin", "xmax", "ymax"))) for t in p.findall("text")]
                 for p in root.iter("page")}
        for key, page in truth.items():
            if volume(key) == name:
                for r in page.regions:
                    shape = _shape(r.polygon)
                    if any(shape.intersection(b).area > 0.1 * shape.area for b in boxes[int(key.rsplit("_", 1)[1])]):
                        found.add((key, r.id))
    return found


def compare(rows):
    """Accuracy of each reader on some regions, and the fine-tuned reader's gain, resampling pages."""
    out = {"regions": sum(len(ids) for ids in rows.values())}
    counts = {}
    for reader, name in READERS.items():
        texts = load(f"{reader}_truth")
        counts[reader] = [(sum(texts[k][r.id] == r.text for r in ids), len(ids), len(ids)) for k, ids in rows.items()]
        out[name] = {"accuracy": prh(*map(sum, zip(*counts[reader])))["H"], "95%": interval(counts[reader])}
    out["gain"] = {"points": out["manga-ocr fine-tuned"]["accuracy"] - out["authors' reader"]["accuracy"],
                   "95%": interval(counts["mocr"], counts["read"])}
    return out


def main():
    assert {volume(k) for k in truth} == SEEN | UNSEEN
    touched = boxed()
    clean = {k: p.regions for k, p in truth.items() if volume(k) in UNSEEN}
    seen = {k: p.regions for k, p in truth.items() if volume(k) in SEEN}
    result = {"reader_alone": {
        "volumes manga-ocr never saw": compare(clean),
        "volumes it was trained on": compare(seen),
        "  of those, regions touching a training text box": compare({k: [r for r in v if (k, r.id) in touched] for k, v in seen.items()}),
        "  of those, the other regions": compare({k: [r for r in v if (k, r.id) not in touched] for k, v in seen.items()}),
        **{name: compare({k: p.regions for k, p in truth.items() if volume(k) == name}) for name in sorted(UNSEEN)},
    }, "end_to_end": {}}
    keys = list(truth)
    for detector in ("DBpp", "medium"):
        both = {r: page_counts(chained(detector, reader=r)) for r in ("read", "mocr")}
        for title, group in (("volumes manga-ocr never saw", UNSEEN), ("volumes it was trained on", SEEN)):
            part = {r: [c for k, c in zip(keys, v) if volume(k) in group] for r, v in both.items()}
            score = {r: prh(*map(sum, zip(*v)))["H"] for r, v in part.items()}
            result["end_to_end"][f"{detector}, {title}"] = {
                "authors' reader": score["read"], "manga-ocr fine-tuned": score["mocr"],
                "gain": {"points": score["mocr"] - score["read"], "95%": interval(part["mocr"], part["read"])}}
    RESULTS.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for name, r in result["reader_alone"].items():
        print(f"{name}: {r['regions']} regions; " + "; ".join(f"{n} {r[n]['accuracy']:.2f}" for n in READERS.values())
              + f"; gain {r['gain']['points']:+.2f} {[round(x, 2) for x in r['gain']['95%']]}")
    for name, r in result["end_to_end"].items():
        print(f"{name}: {r[READERS['read']]:.2f} -> {r['manga-ocr fine-tuned']:.2f}, "
              f"gain {r['gain']['points']:+.2f} {[round(x, 2) for x in r['gain']['95%']]}")


if __name__ == "__main__":
    main()
