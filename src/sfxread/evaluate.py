"""Score a predictions file against the COO annotations.

    sfxread-eval predictions.json --split test

Predictions are JSON, one entry for every page in the split (empty lists are fine):

    {"LoveHina_vol14_3": {
        "regions": [{"id": "a", "polygon": [[x, y], ...], "text": "..."}, ...],
        "links":   [["a", "b"], ...]}}          # region ids in reading order

--match iou  scores a chained system: regions pair up by IoU, so errors compound.
--match id   scores one stage in isolation, as the COO paper does: the stage was given the
             ground-truth regions, and each prediction reuses the ground-truth region id.

"Word losses" puts each ground-truth word the system got wrong down to the first stage that
broke it: a fragment not detected, else a wrong joined reading, else a wrong link.
"""

import argparse
import json
from pathlib import Path

from shapely import make_valid
from shapely.geometry import Polygon

from sfxread.coo import SPLITS, Page, Region, load_split

IOU_THRESHOLD = 0.5
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "coo"


def prh(correct: int, predicted: int, truth: int) -> dict:
    p = correct / predicted if predicted else 0.0
    r = correct / truth if truth else 0.0
    h = 2 * p * r / (p + r) if p + r else 0.0
    return {"P": 100 * p, "R": 100 * r, "H": 100 * h, "correct": correct, "predicted": predicted, "truth": truth}


def _shape(points):
    shape = Polygon(points)
    return shape if shape.is_valid else make_valid(shape)


def match_by_iou(truth: list[Region], pred: list[Region]) -> dict[str, str]:
    """Predicted id -> ground-truth id. First fit in file order, IoU > 0.5, as in the authors' MTSv3/COO_eval."""
    shapes = [(p.id, _shape(p.polygon)) for p in pred]
    matches: dict[str, str] = {}
    for t in truth:
        ts = _shape(t.polygon)
        for pid, ps in shapes:
            if pid in matches or not ts.intersects(ps):
                continue
            inter = ts.intersection(ps).area
            union = ts.area + ps.area - inter
            if union and inter / union > IOU_THRESHOLD:
                matches[pid] = t.id
                break
    return matches


def match_by_id(truth: list[Region], pred: list[Region]) -> dict[str, str]:
    ids = {t.id for t in truth}
    return {p.id: p.id for p in pred if p.id in ids}


def words(regions: list[Region], links: list[tuple[str, ...]]) -> list[tuple[tuple[str, ...], str]]:
    """A word is a link, or a region that is in no link: (region ids in reading order, joined text)."""
    text = {r.id: r.text for r in regions}
    linked = {i for link in links for i in link}
    groups = list(links) + [(r.id,) for r in regions if r.id not in linked]
    return [(g, "".join(text[i] for i in g)) for g in groups]


def parse_predictions(raw: dict, truth: dict[str, Page]) -> dict[str, Page]:
    missing, unknown = truth.keys() - raw.keys(), raw.keys() - truth.keys()
    if missing or unknown:
        raise ValueError(f"{len(missing)} pages missing, {len(unknown)} unknown, e.g. {sorted(missing | unknown)[:3]}")
    pages = {}
    for key, entry in raw.items():
        try:
            regions = [Region(r["id"], [(float(x), float(y)) for x, y in r["polygon"]], r["text"]) for r in entry["regions"]]
            links = [tuple(link) for link in entry["links"]]
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{key}: not in the predictions format ({type(e).__name__}: {e})") from e
        if any(len(r.polygon) < 3 or not isinstance(r.text, str) for r in regions):
            raise ValueError(f"{key}: a region needs 3+ points and a text string")
        ids = [r.id for r in regions]
        used = [i for link in links for i in link]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{key}: duplicate region ids")
        if len(set(used)) != len(used) or not set(used) <= set(ids) or any(len(link) < 2 for link in links):
            raise ValueError(f"{key}: a link needs 2+ known regions, and a region can be in one link only")
        pages[key] = Page(key, truth[key].width, truth[key].height, regions, links)
    return pages


def evaluate(truth: dict[str, Page], pred: dict[str, Page], match=match_by_iou) -> dict:
    n = dict.fromkeys(("det", "det_p", "det_t", "rec", "link", "link_p", "link_t", "e2e", "e2e_p", "e2e_t"), 0)
    losses = dict.fromkeys(("detection", "recognition", "link"), 0)
    for key, t in truth.items():
        p = pred[key]
        matches = match(t.regions, p.regions)
        truth_text = {r.id: r.text for r in t.regions}
        n["det"] += len(matches)
        n["det_p"] += len(p.regions)
        n["det_t"] += len(t.regions)
        n["rec"] += sum(r.text == truth_text[matches[r.id]] for r in p.regions if r.id in matches)

        def to_truth(ids):  # None never equals a ground-truth id
            return tuple(matches.get(i) for i in ids)

        truth_links = set(t.links)
        n["link"] += sum(to_truth(link) in truth_links for link in p.links)
        n["link_p"] += len(p.links)
        n["link_t"] += len(t.links)

        truth_words = dict(words(t.regions, t.links))
        pred_words = words(p.regions, p.links)
        correct = {to_truth(ids) for ids, text in pred_words if truth_words.get(to_truth(ids)) == text}
        n["e2e"] += len(correct)
        n["e2e_p"] += len(pred_words)
        n["e2e_t"] += len(truth_words)

        read = {matches[r.id]: r.text for r in p.regions if r.id in matches}
        for ids, text in truth_words.items():
            if ids in correct:
                continue
            if any(i not in read for i in ids):
                losses["detection"] += 1
            elif "".join(read[i] for i in ids) != text:
                losses["recognition"] += 1
            else:
                losses["link"] += 1
    return {
        "detection": prh(n["det"], n["det_p"], n["det_t"]),
        # Accuracy over matched regions. With --match id and every region predicted, this is the paper's accuracy.
        "recognition": {"accuracy": 100 * n["rec"] / n["det"] if n["det"] else 0.0, "correct": n["rec"], "matched": n["det"]},
        "link": prh(n["link"], n["link_p"], n["link_t"]),
        "end_to_end": prh(n["e2e"], n["e2e_p"], n["e2e_t"]),
        "word_losses": losses,
    }


def table(result: dict) -> str:
    def row(name, m):
        return f"{name:<12}{m['P']:7.2f}{m['R']:7.2f}{m['H']:7.2f}   {m['correct']} correct, {m['predicted']} predicted, {m['truth']} true"

    rec, lost = result["recognition"], result["word_losses"]
    return "\n".join([
        f"{'':12}{'P':>7}{'R':>7}{'Hmean':>7}",
        row("detection", result["detection"]),
        row("link", result["link"]),
        row("end to end", result["end_to_end"]),
        f"recognition accuracy {rec['accuracy']:.2f}   {rec['correct']} of {rec['matched']} matched regions",
        "word losses          " + ", ".join(f"{k} {v}" for k, v in lost.items()) + f", of {result['end_to_end']['truth']} words",
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--split", choices=SPLITS, default="test")
    ap.add_argument("--match", choices=("iou", "id"), default="iou")
    ap.add_argument("--coo", type=Path, default=DEFAULT_ROOT, help="folder made by scripts/fetch_coo.sh")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args()
    try:
        truth = load_split(args.coo, args.split)
        pred = parse_predictions(json.loads(args.predictions.read_text(encoding="utf-8")), truth)
    except (OSError, ValueError) as e:
        raise SystemExit(f"error: {e}")
    result = evaluate(truth, pred, match_by_iou if args.match == "iou" else match_by_id)
    if args.json:
        print(json.dumps({"split": args.split, "match": args.match, "pages": len(truth), **result}, indent=2))
    else:
        print(f"{args.split} split, {len(truth)} pages, matched by {args.match}\n\n{table(result)}")


if __name__ == "__main__":
    main()
