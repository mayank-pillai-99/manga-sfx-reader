"""Score perfect predictions with one stage removed.

These come from the annotations alone. No model is involved: they show the most each stage can
cost end to end, and that the evaluation script gives 100 for a perfect answer.
"""

from dataclasses import replace

from sfxread.coo import load_split
from sfxread.evaluate import DEFAULT_ROOT, evaluate, match_by_id

truth = load_split(DEFAULT_ROOT, "test")
no_links = {k: replace(p, links=[]) for k, p in truth.items()}
for name, pred, match in (
    ("perfect, matched by IoU", truth, None),
    ("perfect, matched by id", truth, match_by_id),
    ("perfect regions and text, no links", no_links, match_by_id),
):
    r = evaluate(truth, pred, match) if match else evaluate(truth, pred)
    print(f"{name:36} det H {r['detection']['H']:6.2f}  rec {r['recognition']['accuracy']:6.2f}  "
          f"link H {r['link']['H']:6.2f}  end-to-end H {r['end_to_end']['H']:6.2f}  ({r['end_to_end']['truth']} words)")
