"""Full-segment edit-path attribution that mirrors the official scorer's Levenshtein tie order.

``src.eval.metrics`` returns aggregate edit counts. Diagnostics sometimes need to know where in a
recording substitutions, deletions and insertions fall, so this module recovers the same optimal
edit path (same tie order: substitution, then deletion, then insertion) and maps every operation
back to a time range through the prediction's timestamps. It never changes how anything is scored:
callers should assert that ``count_edit_ops`` reproduces ``levenshtein_counts`` before trusting the
attribution.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from src.alignment.aligner import _join_tokens, _word_text, is_non_speech_event
from src.eval.metrics import _turns_to_full_text, levenshtein_counts, normalize_eval_text

EQUAL, SUB, DEL, INS = "equal", "sub", "del", "ins"
_ERROR_OPS = (SUB, DEL, INS)

_PARENT_NONE, _PARENT_SUB, _PARENT_DEL, _PARENT_INS = 0, 1, 2, 3


class EditOp(NamedTuple):
    """One step of the edit path over the normalized reference and hypothesis strings."""

    op: str
    ref_index: int
    hyp_index: int


class TimedEdit(NamedTuple):
    """One substitution, deletion or insertion with the timestamps used for region attribution."""

    op: str
    ref_time: float | None
    hyp_time: float | None

    @property
    def time(self) -> float | None:
        """Insertions and substitutions sit on hypothesis speech, deletions on reference speech."""
        return self.hyp_time if self.op in (SUB, INS) else self.ref_time


def _codepoints(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)


def levenshtein_alignment(ref: str, hyp: str) -> list[EditOp]:
    """Return one optimal edit path with exactly the operation mix of ``levenshtein_counts``.

    The scorer resolves equal-cost ties as substitution (or match), then deletion, then insertion.
    The distance table is filled anti-diagonal by anti-diagonal so the same per-cell choice can be
    stored compactly (one byte per cell) and replayed from the end.
    """
    n, m = len(ref), len(hyp)
    if n == 0 and m == 0:
        return []
    ref_codes, hyp_codes = _codepoints(ref), _codepoints(hyp)

    parents: list[np.ndarray] = []
    lows: list[int] = []
    prev_dist = prev2_dist = None
    prev_low = prev2_low = 0
    for d in range(n + m + 1):
        low, high = max(0, d - m), min(n, d)
        size = high - low + 1
        parent = np.zeros(size, dtype=np.uint8)
        dist = np.empty(size, dtype=np.int64)
        if d == 0:
            dist[0] = 0
            parents.append(parent)
            lows.append(low)
            prev2_dist, prev2_low, prev_dist, prev_low = prev_dist, prev_low, dist, low
            continue
        if low == 0:  # cell (0, d): only insertions can reach it
            parent[0] = _PARENT_INS
            dist[0] = d
        if high == d:  # cell (d, 0): only deletions can reach it
            parent[size - 1] = _PARENT_DEL
            dist[size - 1] = d
        first, last = max(1, low), min(n, d - 1)
        if last >= first:
            # Cell (i, d - i) reads (i - 1, d - i - 1) from diagonal d - 2 and both
            # (i - 1, d - i) and (i, d - i - 1) from diagonal d - 1.
            cost = (ref_codes[first - 1 : last] != hyp_codes[d - last - 1 : d - first][::-1]).astype(np.int64)
            sub_cost = prev2_dist[first - 1 - prev2_low : last - prev2_low] + cost
            del_cost = prev_dist[first - 1 - prev_low : last - prev_low] + 1
            ins_cost = prev_dist[first - prev_low : last + 1 - prev_low] + 1
            choice = np.full(last - first + 1, _PARENT_SUB, dtype=np.uint8)
            best_cost = sub_cost
            take = del_cost < best_cost
            best_cost = np.where(take, del_cost, best_cost)
            choice[take] = _PARENT_DEL
            take = ins_cost < best_cost
            best_cost = np.where(take, ins_cost, best_cost)
            choice[take] = _PARENT_INS
            parent[first - low : last + 1 - low] = choice
            dist[first - low : last + 1 - low] = best_cost
        parents.append(parent)
        lows.append(low)
        prev2_dist, prev2_low, prev_dist, prev_low = prev_dist, prev_low, dist, low

    ops: list[EditOp] = []
    i, j = n, m
    while i > 0 or j > 0:
        code = int(parents[i + j][i - lows[i + j]])
        if code == _PARENT_SUB:
            ops.append(EditOp(EQUAL if ref_codes[i - 1] == hyp_codes[j - 1] else SUB, i - 1, j - 1))
            i, j = i - 1, j - 1
        elif code == _PARENT_DEL:
            ops.append(EditOp(DEL, i - 1, -1))
            i -= 1
        else:
            ops.append(EditOp(INS, -1, j - 1))
            j -= 1
    ops.reverse()
    return ops


def count_edit_ops(ops: list[EditOp]) -> dict[str, int]:
    """Count an edit path the same way ``levenshtein_counts`` reports one."""
    subs = dels = ins = 0
    for op, _, _ in ops:
        if op == SUB:
            subs += 1
        elif op == DEL:
            dels += 1
        elif op == INS:
            ins += 1
    return {
        "edits": subs + dels + ins,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_len": sum(1 for op, ref_index, _ in ops if ref_index >= 0),
        "hyp_len": sum(1 for op, _, hyp_index in ops if hyp_index >= 0),
    }


def normalize_with_source_map(text: str) -> tuple[str, list[int]]:
    """Return ``normalize_eval_text(text)`` plus the source index of every normalized character."""
    out: list[str] = []
    source: list[int] = []
    index, length = 0, len(text)
    while index < length:
        char = text[index]
        if char == "[":
            close = text.find("]", index + 1)
            if close != -1:  # the scorer drops the whole bracketed event tag
                index = close + 1
                continue
        if char.isalnum() and char != "_":
            for lowered in char.lower():
                out.append(lowered)
                source.append(index)
        index += 1
    return "".join(out), source


def join_tokens_with_owner(tokens: list[str]) -> tuple[str, list[int]]:
    """Return ``_join_tokens`` output plus the token index behind each character (-1 for separators)."""
    out: list[str] = []
    owner: list[int] = []
    for token_index, raw in enumerate(tokens):
        token = raw.strip()
        if not token:
            continue
        if out:
            prev = out[-1]
            if prev[-1].isascii() and prev[-1].isalnum() and token[0].isascii() and token[0].isalnum():
                out.append(" ")
                owner.append(-1)
        out.append(token)
        owner.extend([token_index] * len(token))
    return "".join(out), owner


def _sorted_speech_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Speech turns in the order and with the filtering ``_turns_to_full_text`` applies."""
    valid = []
    for turn in sorted(turns, key=lambda t: (float(t["start"]), float(t["end"]))):
        text = str(turn.get("text", "")).strip()
        if text and not is_non_speech_event(text):
            valid.append(turn)
    return valid


def char_time_ranges(
    turns: list[dict[str, Any]],
    words: list[dict[str, Any]] | None = None,
) -> list[tuple[float, float] | None] | None:
    """Return (start, end) for every character of the full text of ``turns``.

    Word timestamps are used when they reproduce the exact turn text, otherwise the enclosing turn
    is used. Separator characters carry the gap between neighbours; ``None`` means unknown.
    """
    speech_turns = _sorted_speech_turns(turns)
    text, owner = join_tokens_with_owner([str(t.get("text", "")) for t in speech_turns])
    if text != _turns_to_full_text(turns):
        return None
    if words:
        ordered = sorted(words, key=lambda w: (float(w["start"]), float(w["end"])))
        word_text, word_owner = join_tokens_with_owner([_word_text(w) for w in ordered])
        if word_text == text:
            spans = [(float(w["start"]), float(w["end"])) for w in ordered]
            return _resolve_ranges(word_text, word_owner, spans)
    spans = [(float(t["start"]), float(t["end"])) for t in speech_turns]
    return _resolve_ranges(text, owner, spans)


def _resolve_ranges(
    text: str,
    owner: list[int],
    spans: list[tuple[float, float]],
) -> list[tuple[float, float] | None]:
    ranges: list[tuple[float, float] | None] = [None] * len(text)
    next_owner: list[int | None] = [None] * len(text)
    upcoming = None
    for index in range(len(text) - 1, -1, -1):
        next_owner[index] = upcoming
        if owner[index] >= 0:
            upcoming = owner[index]
    previous_owner = None
    for index, token_index in enumerate(owner):
        if token_index >= 0:
            ranges[index] = spans[token_index]
            previous_owner = token_index
        elif previous_owner is not None and next_owner[index] is not None:
            # a separator sits in the gap between the tokens on either side of it
            ranges[index] = (spans[previous_owner][1], spans[next_owner[index]][0])
    return ranges


def _midpoint(span: tuple[float, float] | None) -> float | None:
    if span is None:
        return None
    start, end = float(span[0]), float(span[1])
    if not (np.isfinite(start) and np.isfinite(end)):
        return None
    return (start + end) / 2.0


def normalized_char_times(
    turns: list[dict[str, Any]],
    words: list[dict[str, Any]] | None = None,
) -> list[float | None]:
    """Time of every character of the scorer's normalized full text; ``None`` when it cannot be placed."""
    ranges = char_time_ranges(turns, words)
    _, source = normalize_with_source_map(_turns_to_full_text(turns))
    if ranges is None:
        return [None] * len(source)
    return [_midpoint(ranges[index]) for index in source]


def timed_edits(
    ref_turns: list[dict[str, Any]],
    hyp_turns: list[dict[str, Any]],
    hyp_words: list[dict[str, Any]] | None = None,
) -> list[TimedEdit]:
    """Return every error operation between two turn lists, each placed on the recording timeline."""
    ref_norm, ref_source = normalize_with_source_map(_turns_to_full_text(ref_turns))
    hyp_norm, hyp_source = normalize_with_source_map(_turns_to_full_text(hyp_turns))
    ref_ranges = char_time_ranges(ref_turns)
    hyp_ranges = char_time_ranges(hyp_turns, hyp_words)

    def _time(ranges, source, index):
        if ranges is None or index < 0:
            return None
        return _midpoint(ranges[source[index]])

    return [
        TimedEdit(op, _time(ref_ranges, ref_source, ref_index), _time(hyp_ranges, hyp_source, hyp_index))
        for op, ref_index, hyp_index in levenshtein_alignment(ref_norm, hyp_norm)
        if op in _ERROR_OPS
    ]


def attribute_by_regions(edits: list[TimedEdit], regions: list[tuple[float, float]]) -> list[dict[str, int]]:
    """Count error operations per half-open [start, end) region; unmatched operations are reported."""
    counts = [{"sub": 0, "del": 0, "ins": 0} for _ in regions]
    unplaced = {"sub": 0, "del": 0, "ins": 0}
    for edit in edits:
        time = edit.time
        target = unplaced
        if time is not None:
            for index, (start, end) in enumerate(regions):
                if start <= time < end:
                    target = counts[index]
                    break
        target["sub" if edit.op == SUB else "del" if edit.op == DEL else "ins"] += 1
    return [{"sub": c["sub"], "del": c["del"], "ins": c["ins"]} for c in counts] + [
        {"sub": unplaced["sub"], "del": unplaced["del"], "ins": unplaced["ins"]}
    ]


def verify_against_scorer(ref_text: str, hyp_text: str) -> dict[str, int]:
    """Assert the edit path reproduces the official counts and return them."""
    official = levenshtein_counts(normalize_eval_text(ref_text), normalize_eval_text(hyp_text))
    replayed = count_edit_ops(
        levenshtein_alignment(normalize_eval_text(ref_text), normalize_eval_text(hyp_text))
    )
    for key in ("edits", "substitutions", "deletions", "insertions", "ref_len", "hyp_len"):
        if official[key] != replayed[key]:
            raise AssertionError(f"Edit path disagrees with scorer on {key}: {official[key]} != {replayed[key]}")
    return official
