"""Hand-built cases. Every expected number can be worked out on paper."""

import json
import sys

import pytest

from sfxread.coo import Page, Region, load_split
from sfxread.evaluate import evaluate, main, match_by_id, match_by_iou, parse_predictions


def box(x, y, w=10, h=10):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def region(id, x, text, w=10, h=10, y=0):
    return Region(id, box(x, y, w, h), text)


def page(regions, links=(), key="p"):
    return Page(key, 1000, 1000, list(regions), [tuple(x) for x in links])


# One split word (ドド + ドン) and one whole word (ザッ): 3 regions, 1 link, 2 words.
TRUTH = page([region("a", 0, "ドド"), region("b", 100, "ドン"), region("c", 200, "ザッ")], [("a", "b")])


def predicted(texts=("ドド", "ドン", "ザッ"), links=(("1", "2"),), drop=()):
    regions = [region(str(i + 1), 100 * i, t) for i, t in enumerate(texts) if str(i + 1) not in drop]
    return page(regions, links)


def score(pred, truth=TRUTH, match=match_by_iou):
    return evaluate({"p": truth}, {"p": pred}, match)


def counts(metric):
    return metric["correct"], metric["predicted"], metric["truth"]


def test_perfect_answer_scores_100():
    r = score(predicted())
    assert [r[k]["H"] for k in ("detection", "link", "end_to_end")] == [100, 100, 100]
    assert r["recognition"]["accuracy"] == 100
    assert r["word_losses"] == {"detection": 0, "recognition": 0, "link": 0}


@pytest.mark.parametrize("height, matched", [(4, 0), (5, 0), (6, 1), (10, 1), (19, 1), (20, 0)])
def test_iou_must_be_above_one_half(height, matched):
    # Truth is 10x10, so IoU is height/10 below 10 and 10/height above it. Exactly 0.5 is not a match.
    r = score(page([region("1", 0, "", h=height)]), page([region("a", 0, "")]))
    assert r["detection"]["correct"] == matched


def test_duplicate_detection_counts_once():
    r = score(page([region("1", 0, "ア"), region("2", 0, "ア")]), page([region("a", 0, "ア")]))
    assert counts(r["detection"]) == (1, 2, 1)
    assert r["detection"]["H"] == pytest.approx(200 / 3)


def test_first_fit_takes_the_first_match_not_the_best():
    # The authors' rule: "1" overlaps by 0.6 and comes first, so it wins over the exact "2".
    truth = [region("a", 0, "")]
    assert match_by_iou(truth, [region("1", 0, "", h=6), region("2", 0, "")]) == {"1": "a"}


def test_one_detection_cannot_match_two_regions():
    truth = [region("a", 0, ""), region("b", 0, "")]
    assert match_by_iou(truth, [region("1", 0, "")]) == {"1": "a"}


@pytest.mark.parametrize("shift, matched", [(3, True), (4, False)])
def test_iou_of_shifted_boxes(shift, matched):
    # 10x10 boxes: IoU is 70/130 = 0.54 at shift 3 and 60/140 = 0.43 at shift 4.
    assert bool(match_by_iou([region("a", 0, "")], [region("1", shift, "")])) == matched


def test_overlap_uses_the_polygon_not_its_bounding_box():
    # An L covering 36 of a 10x10 box: the bounding boxes are equal, the IoU is 0.36.
    ell = [(0, 0), (10, 0), (10, 2), (2, 2), (2, 10), (0, 10)]
    assert match_by_iou([Region("a", ell, "")], [region("1", 0, "")]) == {}


def test_self_crossing_prediction_does_not_crash():
    bow_tie = Region("1", [(0, 0), (10, 10), (10, 0), (0, 10)], "")
    assert match_by_iou([region("a", 0, "")], [bow_tie]) == {}


def test_misread_fragment_loses_the_whole_word():
    r = score(predicted(texts=("ドド", "ドシ", "ザッ")))
    assert (r["recognition"]["correct"], r["recognition"]["matched"]) == (2, 3)
    assert r["link"]["H"] == 100
    assert counts(r["end_to_end"]) == (1, 2, 2)
    assert r["word_losses"] == {"detection": 0, "recognition": 1, "link": 0}


def test_end_to_end_compares_the_joined_text():
    # Both fragments are misread, but the word still comes out as ドドドン.
    r = score(predicted(texts=("ド", "ドドン", "ザッ")))
    assert r["recognition"]["correct"] == 1
    assert counts(r["end_to_end"]) == (2, 2, 2)


def test_missing_link_costs_precision_and_recall():
    r = score(predicted(links=()))
    assert counts(r["link"]) == (0, 0, 1)
    assert counts(r["end_to_end"]) == (1, 3, 2)  # ドド and ドン are now two wrong words
    assert r["end_to_end"]["H"] == pytest.approx(40)
    assert r["word_losses"] == {"detection": 0, "recognition": 0, "link": 1}


def test_link_in_the_wrong_order_is_wrong():
    r = score(predicted(links=(("2", "1"),)))
    assert counts(r["link"]) == (0, 1, 1)
    assert counts(r["end_to_end"]) == (1, 2, 2)


def test_wrong_link_also_destroys_a_whole_word():
    r = score(predicted(links=(("1", "2", "3"),)))
    assert counts(r["link"]) == (0, 1, 1)
    assert counts(r["end_to_end"]) == (0, 1, 2)
    assert r["word_losses"]["link"] == 2


def test_missed_region_breaks_the_later_stages():
    r = score(predicted(links=(), drop=("1",)))
    assert counts(r["detection"]) == (2, 2, 3)
    assert (r["recognition"]["correct"], r["recognition"]["matched"]) == (2, 2)
    assert counts(r["link"]) == (0, 0, 1)
    assert counts(r["end_to_end"]) == (1, 2, 2)
    assert r["word_losses"] == {"detection": 1, "recognition": 0, "link": 0}


def test_link_to_an_unmatched_region_is_wrong():
    pred = page([region("1", 0, "ドド"), region("2", 500, "ドン"), region("3", 200, "ザッ")], [("1", "2")])
    r = score(pred)
    assert counts(r["link"]) == (0, 1, 1)
    assert counts(r["end_to_end"]) == (1, 2, 2)


def test_split_word_found_as_one_region_gets_no_credit():
    truth = page([region("a", 0, "ドド"), region("b", 10, "ドン")], [("a", "b")])
    r = score(page([region("1", 0, "ドドドン", w=20)]), truth)
    assert counts(r["end_to_end"]) == (0, 1, 1)


def test_match_by_id_ignores_the_polygon():
    pred = page([region("a", 900, "ドド"), region("b", 900, "ドン"), region("c", 900, "ザッ")], [("a", "b")])
    assert score(pred, match=match_by_id)["end_to_end"]["H"] == 100


def test_empty_pages():
    assert score(page([]))["end_to_end"]["H"] == 0
    r = score(predicted(), page([]))
    assert counts(r["detection"]) == (0, 3, 0)
    assert r["detection"]["H"] == 0


def test_counts_are_pooled_over_pages():
    truth = {"p": TRUTH, "q": page([region("a", 0, "ア")], key="q")}
    r = evaluate(truth, {"p": page([]), "q": page([region("1", 0, "ア")], key="q")})
    assert counts(r["detection"]) == (1, 1, 4)
    assert r["detection"]["H"] == pytest.approx(40)  # not the 50 that averaging per page would give


GOOD = {"id": "1", "polygon": [[0, 0], [1, 0], [1, 1]], "text": "ア"}


@pytest.mark.parametrize("raw, message", [
    ({}, "1 pages missing"),
    ({"p": {"regions": [], "links": []}, "z": {"regions": [], "links": []}}, "1 unknown"),
    ({"p": {"regions": [GOOD]}}, "KeyError"),
    ({"p": {"regions": [GOOD, GOOD], "links": []}}, "duplicate"),
    ({"p": {"regions": [GOOD], "links": [["1"]]}}, "2\\+ known regions"),
    ({"p": {"regions": [GOOD], "links": [["1", "9"]]}}, "2\\+ known regions"),
    ({"p": {"regions": [GOOD | {"polygon": [[0, 0], [1, 1]]}], "links": []}}, "3\\+ points"),
    ({"p": {"regions": [GOOD | {"text": None}], "links": []}}, "text string"),
])
def test_bad_predictions_are_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        parse_predictions(raw, {"p": TRUTH})


XML = """<?xml version='1.0' encoding='utf-8'?>
<book title="B"><pages>
<page height="50" index="0" width="60" />
<page height="50" index="1" width="60">
<onomatopoeia id="1" x0="0" y0="0" x1="10" y1="10">ドド</onomatopoeia>
<onomatopoeia id="2" x0="20" y0="0" x1="30" y1="0" x2="30" y2="10">ドン</onomatopoeia>
<onomatopoeia_link2 id="3" link0="1" link1="2" />
</page></pages></book>"""


@pytest.fixture
def coo(tmp_path):
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "B.xml").write_text(XML, encoding="utf-8")
    (tmp_path / "books_test.txt").write_bytes(b"B\r\n")  # upstream lists use CRLF
    return tmp_path


def test_loader(coo):
    pages = load_split(coo, "test")
    assert list(pages) == ["B_0", "B_1"]
    assert pages["B_0"].regions == []
    p = pages["B_1"]
    assert (p.width, p.height) == (60, 50)
    assert p.regions[0].polygon == box(0, 0)  # two corners become a rectangle
    assert len(p.regions[1].polygon) == 3
    assert p.links == [("1", "2")]


def run_cli(monkeypatch, coo, raw, *extra):
    path = coo / "pred.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["sfxread-eval", str(path), "--coo", str(coo), *extra])
    main()


def test_cli(monkeypatch, capsys, coo):
    raw = {"B_0": {"regions": [], "links": []}, "B_1": {
        "regions": [{"id": "x", "polygon": box(0, 0), "text": "ドド"},
                    {"id": "y", "polygon": [[20, 0], [30, 0], [30, 10]], "text": "ドン"}],
        "links": [["x", "y"]]}}
    run_cli(monkeypatch, coo, raw, "--json")
    out = json.loads(capsys.readouterr().out)
    assert (out["pages"], out["end_to_end"]["H"]) == (2, 100)
    run_cli(monkeypatch, coo, raw)
    assert "end to end   100.00 100.00 100.00" in capsys.readouterr().out


def test_cli_reports_missing_pages(monkeypatch, coo):
    with pytest.raises(SystemExit, match="2 pages missing"):
        run_cli(monkeypatch, coo, {})
