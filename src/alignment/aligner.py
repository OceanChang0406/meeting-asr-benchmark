"""Alignment Engine v1: nearest-neighbor recovery, pause smoothing, and speaker similarity."""

from __future__ import annotations

import math
import re
from typing import Any

_NON_SPEECH_RE = re.compile(r"^\[[^\]]+\]$")


def is_non_speech_event(text: str) -> bool:
    """Return True if text is a bracketed non-speech tag such as [Silence] or [Environmental Sounds]."""
    return bool(_NON_SPEECH_RE.fullmatch(text.strip()))


def _word_text(word: dict[str, Any]) -> str:
    return str(word.get("text", word.get("word", "")))


def _nearest_speaker(
    start: float,
    end: float,
    turns: list[dict[str, Any]],
    tolerance: float,
) -> str | None:
    best_speaker: str | None = None
    max_overlap = 0.0
    for turn in turns:
        overlap = min(end, float(turn["end"])) - max(start, float(turn["start"]))
        if overlap > max_overlap:
            max_overlap = overlap
            best_speaker = str(turn["speaker"])
    if max_overlap > 0.0 and best_speaker is not None:
        return best_speaker

    if tolerance <= 0 or not turns:
        return None

    min_dist = tolerance + 1e-9
    nearest: str | None = None
    for turn in turns:
        t_start = float(turn["start"])
        t_end = float(turn["end"])
        if end <= t_start:
            dist = t_start - end
        elif start >= t_end:
            dist = start - t_end
        else:
            dist = 0.0
        if dist <= tolerance and dist < min_dist:
            min_dist = dist
            nearest = str(turn["speaker"])
    return nearest


def _join_tokens(tokens: list[str]) -> str:
    """Join word tokens cleanly, inserting spaces only between adjacent ASCII alphanumeric tokens."""
    out: list[str] = []
    for raw in tokens:
        tok = raw.strip()
        if not tok:
            continue
        if out:
            prev = out[-1]
            if prev[-1].isascii() and prev[-1].isalnum() and tok[0].isascii() and tok[0].isalnum():
                out.append(" ")
        out.append(tok)
    return "".join(out)


def align_words_to_turns(
    words: list[dict[str, Any]],
    diarization_turns: list[dict[str, Any]],
    *,
    nearest_tolerance: float = 0.5,
    pause_gap: float = 0.25,
    tight_gap: float = 0.06,
    island_max_duration: float = 0.4,
    island_max_words: int = 2,
    turn_pause_split: float = 1.5,
) -> dict[str, Any]:
    """Align ASR word timestamps with speaker diarization turns and apply boundary smoothing."""
    aligned: list[dict[str, Any]] = []
    for w in words:
        start = float(w["start"])
        end = max(start, float(w["end"]))
        speaker = _nearest_speaker(start, end, diarization_turns, nearest_tolerance)
        aligned.append(
            {
                "start": start,
                "end": end,
                "text": _word_text(w),
                "speaker": speaker,
            }
        )

    n = len(aligned)
    orig_speakers = [item["speaker"] for item in aligned]
    # Step 2: Pause-aware boundary snapping for 1-word boundary spillovers (order-independent).
    for i in range(n - 1):
        curr = aligned[i]
        nxt = aligned[i + 1]
        curr_spk = orig_speakers[i]
        nxt_spk = orig_speakers[i + 1]
        if curr_spk is None or nxt_spk is None or curr_spk == nxt_spk:
            continue
        gap_curr_nxt = nxt["start"] - curr["end"]
        if gap_curr_nxt > tight_gap:
            continue
        gap_before = (curr["start"] - aligned[i - 1]["end"]) if i - 1 >= 0 else 0.0
        gap_after = (aligned[i + 2]["start"] - nxt["end"]) if i + 2 < n else 0.0
        # Trailing spillover: curr is continuous with prior speech, tight to nxt, then a clear pause after nxt.
        if i + 2 < n and gap_after >= pause_gap and gap_before < pause_gap:
            nxt["speaker"] = curr_spk
            continue
        # Leading spillover: clear pause before curr, tight to nxt, and nxt continues into following speech.
        if i - 1 >= 0 and gap_before >= pause_gap and gap_after < pause_gap:
            curr["speaker"] = nxt_spk

    # Step 3: Micro-island smoothing (only when surrounded by the same non-None speaker).
    if aligned:
        runs: list[list[int]] = []
        for idx, item in enumerate(aligned):
            if runs and aligned[runs[-1][0]]["speaker"] == item["speaker"]:
                runs[-1].append(idx)
            else:
                runs.append([idx])

        for r_idx in range(1, len(runs) - 1):
            run = runs[r_idx]
            prev_spk = aligned[runs[r_idx - 1][0]]["speaker"]
            next_spk = aligned[runs[r_idx + 1][0]]["speaker"]
            if prev_spk is None or prev_spk != next_spk:
                continue
            run_dur = aligned[run[-1]]["end"] - aligned[run[0]]["start"]
            if len(run) <= island_max_words and run_dur <= island_max_duration:
                for idx in run:
                    aligned[idx]["speaker"] = prev_spk

    # Step 4: Merge consecutive same-speaker words into readable speaker turns.
    turns: list[dict[str, Any]] = []
    cur_tokens: list[str] = []
    cur_start = 0.0
    cur_end = 0.0
    cur_spk: str | None = None

    for idx, item in enumerate(aligned):
        if idx == 0:
            cur_start = item["start"]
            cur_end = item["end"]
            cur_spk = item["speaker"]
            cur_tokens = [item["text"]]
        elif item["speaker"] == cur_spk and (
            turn_pause_split <= 0.0 or (item["start"] - cur_end) < turn_pause_split
        ):
            cur_end = max(cur_end, item["end"])
            cur_tokens.append(item["text"])
        else:
            joined = _join_tokens(cur_tokens)
            if joined:
                turns.append(
                    {
                        "start": cur_start,
                        "end": cur_end,
                        "speaker": cur_spk,
                        "text": joined,
                    }
                )
            cur_start = item["start"]
            cur_end = item["end"]
            cur_spk = item["speaker"]
            cur_tokens = [item["text"]]

    if aligned:
        joined = _join_tokens(cur_tokens)
        if joined:
            turns.append(
                {
                    "start": cur_start,
                    "end": cur_end,
                    "speaker": cur_spk,
                    "text": joined,
                }
            )

    unassigned = sum(1 for item in aligned if item["speaker"] is None)
    return {
        "words": aligned,
        "turns": turns,
        "unassigned_words": unassigned,
    }


def cosine_similarity(v1: Any, v2: Any) -> float:
    """Compute cosine similarity between two 1D vectors."""
    vec1 = [float(x) for x in v1]
    vec2 = [float(x) for x in v2]
    norm1 = math.sqrt(sum(x * x for x in vec1))
    norm2 = math.sqrt(sum(x * x for x in vec2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(vec1, vec2)) / (norm1 * norm2)


def compute_centroid_similarity(centroids: dict[str, Any] | None) -> dict[str, float]:
    """Compute pairwise cosine similarity between speaker centroids."""
    if not centroids or len(centroids) < 2:
        return {}
    speakers = sorted(centroids.keys())
    sims: dict[str, float] = {}
    for i in range(len(speakers)):
        for j in range(i + 1, len(speakers)):
            s1, s2 = speakers[i], speakers[j]
            sims[f"{s1}__{s2}"] = round(cosine_similarity(centroids[s1], centroids[s2]), 4)
    return sims
