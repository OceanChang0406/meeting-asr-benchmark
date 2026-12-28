"""Opt-in offline consensus edits on three normalized, turn-separated transcripts."""

from itertools import accumulate
from typing import Sequence

from src.eval.attribution import EQUAL, SUB, levenshtein_alignment

Edit = tuple[int, int, str]

# Preserve common numerals, negations and modality markers in both scripts.
_PROTECTED = frozenset(
    "零〇幺一二三四五六七八九十百千萬万億亿兩两無无不否沒没未非莫勿別别禁止拒絕绝必須须需該该應应要能可會会得行確确定肯同意"
)


def _eligible(before: str, after: str) -> bool:
    return before != after and all("一" <= ch <= "鿿" and ch not in _PROTECTED for ch in before + after)


def _proposals(main: str, peer: str, cuts: set[int], peer_cuts: set[int]) -> set[Edit]:
    forward = {
        op.ref_index: op.hyp_index for op in levenshtein_alignment(main, peer)
        if op.op in (EQUAL, SUB)
    }
    reverse = {
        len(main) - 1 - op.ref_index: len(peer) - 1 - op.hyp_index
        for op in levenshtein_alignment(main[::-1], peer[::-1]) if op.op in (EQUAL, SUB)
    }

    # Repeated characters can shift the peer offset while preserving the same vote.
    def singles(path: dict[int, int]) -> set[Edit]:
        return {
            (i, i + 1, peer[j]) for i, j in path.items()
            if path.get(i - 1) == j - 1 and path.get(i + 1) == j + 1
            and i not in cuts and i + 1 not in cuts
            and j not in peer_cuts and j + 1 not in peer_cuts
            and main[i - 1] == peer[j - 1] and main[i + 1] == peer[j + 1]
            and _eligible(main[i], peer[j])
        }

    edits = singles(forward) & singles(reverse)
    # Phrase anchors require identical offsets in both alignments.
    exact = {i: j for i, j in forward.items() if reverse.get(i) == j and main[i] == peer[j]}
    anchors = [(i, j) for i, j in exact.items() if exact.get(i + 1) == j + 1]
    for (i, j), (end, stop) in zip(anchors, anchors[1:]):
        start, pos = i + 2, j + 2
        if not (0 <= end - start <= 4 and 0 <= stop - pos <= 4):
            continue
        if end - start == stop - pos == 1:
            continue
        if cuts.intersection(range(i + 1, end + 2)) or peer_cuts.intersection(range(j + 1, stop + 2)):
            continue
        if _eligible(main[start:end], peer[pos:stop]):
            edits.add((start, end, peer[pos:stop]))
    return edits


def fuse_transcripts(
    main: Sequence[str], first: Sequence[str], second: Sequence[str], *, policy: str = "G"
) -> tuple[str, list[Edit]]:
    """Return joined text and sorted (start, exclusive end, replacement) edits on the main string.

    Provide normalized turns from three systems. A preserves the main draft, F allows
    consensus deletions and G filters pure deletions. No timing or speaker inference.
    """
    if policy not in ("A", "F", "G"):
        raise ValueError("policy must be A, F or G")
    for turns in (main, first, second):
        if not isinstance(turns, (list, tuple)) or not all(isinstance(t, str) for t in turns):
            raise ValueError("each transcript must be a list or tuple of normalized strings")
    text = "".join(main)
    if policy == "A" or not text or not any(first) or not any(second):
        return text, []
    cuts = set(accumulate(map(len, main)))
    left, right = (
        _proposals(text, "".join(turns), cuts, set(accumulate(map(len, turns))))
        for turns in (first, second)
    )
    agreed = left & right
    singles = {a for a, b, x in agreed if b - a == len(x) == 1}
    edits = sorted(
        (a, b, x) for a, b, x in agreed
        if (x or policy == "F") and (b - a == len(x) == 1 or singles.isdisjoint(range(a, b)))
    )
    chunks = []
    cursor = 0
    for start, end, replacement in edits:
        if start < cursor:
            raise ValueError("overlapping consensus edits")
        chunks.extend((text[cursor:start], replacement))
        cursor = end
    return "".join(chunks) + text[cursor:], edits
