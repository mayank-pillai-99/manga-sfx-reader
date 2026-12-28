"""Join the fragments of a split sound effect with rules. No model is trained.

Two fragments are joined when all of these hold:

1. Close: the gap between them is at most `gap` times the size of the larger one (size is the square root of its area).
2. In reading order: the second lies to the right of the first, or below it.
3. Alike: the larger has at most `ratio` times the area of the smaller.
4. The text says so. Either the second fragment starts with a character that cannot start a word (ッ, ン, ー and
   similar), or the joined text is a word in the training labels, counted at least `known` times. `text` picks which of
   these count: "tail", "word", "either", or "none" to go by position alone.
5. The first fragment is not already a finished word: with `whole`, one that is in the training labels as a full word at
   least `whole` times as often as the joined text blocks the join.

Closest pairs are joined first. A fragment has at most one fragment before it and one after it.
"""

import math
from collections import Counter

from sfxread.evaluate import _shape, words

TAIL = set("ッっンんーァィゥェォャュョヮぁぃぅぇぉゃゅょゎ~〜～・!！?？゛゜…")


def vocabulary(pages):
    """How often each full word occurs in some labels, with the fragments of a link joined."""
    return Counter(text for page in pages.values() for _, text in words(page.regions, page.links))


def candidates(page, limit=4.0):
    """Every ordered pair of regions near enough to consider: (gap, area ratio, first, second)."""
    shapes = [(r, _shape(r.polygon)) for r in page.regions]
    found = []
    for i, (a, sa) in enumerate(shapes):
        for b, sb in shapes[i + 1:]:
            big, small = max(sa.area, sb.area), max(min(sa.area, sb.area), 1)
            gap = sa.distance(sb) / math.sqrt(max(big, 1))
            if gap > limit:
                continue
            dx, dy = sb.centroid.x - sa.centroid.x, sb.centroid.y - sa.centroid.y
            forward = dx > 0 if abs(dx) > abs(dy) else dy > 0
            found.append((gap, big / small, *((a, b) if forward else (b, a))))
    return sorted(found, key=lambda c: c[0])


def link(pairs, vocab, gap, ratio, text="either", known=1, whole=None):
    after, before = {}, {}
    for distance, scale, a, b in pairs:
        if distance > gap or scale > ratio or a.id in after or b.id in before or not a.text or not b.text:
            continue
        joined = a.text + b.text
        tail, word = b.text[0] in TAIL, vocab[joined] >= known
        if not {"tail": tail, "word": word, "either": tail or word, "both": tail and word, "none": True}[text]:
            continue
        if whole is not None and vocab[a.text] > whole * vocab[joined]:
            continue
        end = b.id  # never close a loop
        while end in after:
            end = after[end]
        if end == a.id:
            continue
        after[a.id], before[b.id] = b.id, a.id
    links = []
    for start in after:
        if start not in before:
            chain = [start]
            while chain[-1] in after:
                chain.append(after[chain[-1]])
            links.append(tuple(chain))
    return links
