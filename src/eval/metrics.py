"""ASR and speaker diarization metrics: CER, cpCER, DER, and benchmark JSON loaders."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.alignment.aligner import _join_tokens, _word_text, is_non_speech_event
from src.asr.cohere_patch import count_non_punct_chars

_BRACKET_EVENT_RE = re.compile(r"\[[^\]]*\]")


def normalize_eval_text(text: str) -> str:
    """Strip non-speech tags and punctuation, keeping lowercased Unicode alphanumeric characters."""
    cleaned = _BRACKET_EVENT_RE.sub("", text)
    return "".join(ch.lower() for ch in cleaned if ch.isalnum() and ch != "_")


def levenshtein_counts(ref: str, hyp: str) -> dict[str, int]:
    """Compute character-level Levenshtein distance and substitution/deletion/insertion counts."""
    ref_len = len(ref)
    hyp_len = len(hyp)
    if ref == hyp:
        return {
            "edits": 0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
            "ref_len": ref_len,
            "hyp_len": hyp_len,
        }

    # Trim identical prefix and suffix without changing optimal edit counts.
    prefix = 0
    limit = min(ref_len, hyp_len)
    while prefix < limit and ref[prefix] == hyp[prefix]:
        prefix += 1

    r_end = ref_len
    h_end = hyp_len
    while r_end > prefix and h_end > prefix and ref[r_end - 1] == hyp[h_end - 1]:
        r_end -= 1
        h_end -= 1

    r_sub = ref[prefix:r_end]
    h_sub = hyp[prefix:h_end]
    n = len(r_sub)
    m = len(h_sub)

    if n == 0:
        return {
            "edits": m,
            "substitutions": 0,
            "deletions": 0,
            "insertions": m,
            "ref_len": ref_len,
            "hyp_len": hyp_len,
        }
    if m == 0:
        return {
            "edits": n,
            "substitutions": 0,
            "deletions": n,
            "insertions": 0,
            "ref_len": ref_len,
            "hyp_len": hyp_len,
        }

    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        rc = r_sub[i - 1]
        cur = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * m
        for j in range(1, m + 1):
            cost = 0 if rc == h_sub[j - 1] else 1
            p_sub = prev[j - 1]
            cand_sub = (p_sub[0] + cost, p_sub[1] + cost, p_sub[2], p_sub[3])

            p_del = prev[j]
            cand_del = (p_del[0] + 1, p_del[1], p_del[2] + 1, p_del[3])

            p_ins = cur[j - 1]
            cand_ins = (p_ins[0] + 1, p_ins[1], p_ins[2], p_ins[3] + 1)

            best = cand_sub
            if cand_del[0] < best[0]:
                best = cand_del
            if cand_ins[0] < best[0]:
                best = cand_ins
            cur[j] = best
        prev = cur

    edits, subs, dels, ins = prev[m]
    return {
        "edits": edits,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_len": ref_len,
        "hyp_len": hyp_len,
    }


def _turns_to_full_text(turns: list[dict[str, Any]]) -> str:
    sorted_turns = sorted(turns, key=lambda t: (float(t["start"]), float(t["end"])))
    parts: list[str] = []
    for t in sorted_turns:
        txt = str(t.get("text", "")).strip()
        if not txt or is_non_speech_event(txt):
            continue
        parts.append(txt)
    return _join_tokens(parts)


def compute_cer(ref_text: str, hyp_text: str) -> dict[str, Any]:
    """Compute normalized Character Error Rate (CER)."""
    ref_norm = normalize_eval_text(ref_text)
    hyp_norm = normalize_eval_text(hyp_text)
    counts = levenshtein_counts(ref_norm, hyp_norm)
    if counts["ref_len"] == 0:
        cer = 0.0 if counts["hyp_len"] == 0 else 1.0
    else:
        cer = counts["edits"] / counts["ref_len"]
    return {
        "cer": round(cer, 6),
        "edits": counts["edits"],
        "substitutions": counts["substitutions"],
        "deletions": counts["deletions"],
        "insertions": counts["insertions"],
        "ref_chars": counts["ref_len"],
        "hyp_chars": counts["hyp_len"],
    }


def _group_normalized_text_by_speaker(
    turns: list[dict[str, Any]],
) -> tuple[dict[str, str], int]:
    unassigned_chars = 0
    sorted_turns = sorted(turns, key=lambda t: (float(t["start"]), float(t["end"])))
    grouped: dict[str, list[str]] = {}
    for t in sorted_turns:
        spk = t.get("speaker")
        text = str(t.get("text", "")).strip()
        if spk is None:
            if not is_non_speech_event(text):
                unassigned_chars += len(normalize_eval_text(text))
            continue
        norm = normalize_eval_text(text)
        if not norm:
            continue
        grouped.setdefault(str(spk), []).append(norm)
    return {spk: "".join(chunks) for spk, chunks in grouped.items()}, unassigned_chars


def compute_cpcer(ref_turns: list[dict[str, Any]], hyp_turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute concatenated minimum-permutation Character Error Rate (cpCER)."""
    ref_by_spk, _ = _group_normalized_text_by_speaker(ref_turns)
    # Unassigned speech incurs insertions and cannot match a reference speaker.
    hyp_by_spk, unassigned_chars = _group_normalized_text_by_speaker(hyp_turns)

    ref_spks = sorted(ref_by_spk.keys())
    hyp_spks = sorted(hyp_by_spk.keys())
    total_ref_chars = sum(len(v) for v in ref_by_spk.values())
    total_hyp_chars = unassigned_chars + sum(len(v) for v in hyp_by_spk.values())

    n = max(len(ref_spks), len(hyp_spks))
    if n == 0:
        return {
            "cpcer": 1.0 if unassigned_chars else 0.0,
            "edits": unassigned_chars,
            "ref_chars": 0,
            "hyp_chars": total_hyp_chars,
            "speaker_mapping": {},
            "ref_speakers": [],
            "hyp_speakers": [],
        }

    cost_matrix = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        r_txt = ref_by_spk[ref_spks[i]] if i < len(ref_spks) else ""
        for j in range(n):
            h_txt = hyp_by_spk[hyp_spks[j]] if j < len(hyp_spks) else ""
            cost_matrix[i, j] = levenshtein_counts(r_txt, h_txt)["edits"]

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    total_edits = unassigned_chars + int(cost_matrix[row_ind, col_ind].sum())
    mapping: dict[str, str] = {}
    for r, c in zip(row_ind, col_ind):
        if r < len(ref_spks) and c < len(hyp_spks):
            mapping[ref_spks[r]] = hyp_spks[c]

    if total_ref_chars == 0:
        cpcer = 0.0 if total_hyp_chars == 0 else 1.0
    else:
        cpcer = total_edits / total_ref_chars

    return {
        "cpcer": round(cpcer, 6),
        "edits": total_edits,
        "ref_chars": total_ref_chars,
        "hyp_chars": total_hyp_chars,
        "speaker_mapping": mapping,
        "ref_speakers": ref_spks,
        "hyp_speakers": hyp_spks,
    }


def _valid_diarization_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid: list[dict[str, Any]] = []
    for t in turns:
        spk = t.get("speaker")
        if spk is None:
            continue
        txt = str(t.get("text", ""))
        if txt.strip() and is_non_speech_event(txt):
            continue
        start = max(0.0, float(t["start"]))
        end = max(0.0, float(t["end"]))
        if end > start:
            valid.append({"start": start, "end": end, "speaker": str(spk)})
    return valid


def compute_der(
    ref_turns: list[dict[str, Any]],
    hyp_turns: list[dict[str, Any]],
    *,
    collar: float = 0.25,
    step: float = 0.01,
) -> dict[str, Any]:
    """Compute frame-based Diarization Error Rate (DER) with optimal 1-to-1 speaker mapping."""
    valid_ref = _valid_diarization_turns(ref_turns)
    valid_hyp = _valid_diarization_turns(hyp_turns)

    ref_spks = sorted({t["speaker"] for t in valid_ref})
    hyp_spks = sorted({t["speaker"] for t in valid_hyp})

    max_end = max([0.0] + [t["end"] for t in valid_ref] + [t["end"] for t in valid_hyp])
    n_frames = int(math.ceil(max_end / step)) if max_end > 0 else 0

    if n_frames == 0 or (not valid_ref and not valid_hyp):
        return {
            "der": 0.0,
            "missed_rate": 0.0,
            "false_alarm_rate": 0.0,
            "confusion_rate": 0.0,
            "total_ref_speech_sec": 0.0,
            "missed_speech_sec": 0.0,
            "false_alarm_sec": 0.0,
            "speaker_confusion_sec": 0.0,
            "collar": collar,
            "speaker_mapping": {},
            "ref_speakers": ref_spks,
            "hyp_speakers": hyp_spks,
        }

    ref_idx = {spk: i for i, spk in enumerate(ref_spks)}
    hyp_idx = {spk: j for j, spk in enumerate(hyp_spks)}

    ref_active = np.zeros((n_frames, len(ref_spks)), dtype=bool)
    hyp_active = np.zeros((n_frames, len(hyp_spks)), dtype=bool)

    eval_mask = np.ones(n_frames, dtype=bool)
    for t in valid_ref:
        s_i = max(0, min(n_frames, int(round(t["start"] / step))))
        e_i = max(0, min(n_frames, int(round(t["end"] / step))))
        if e_i > s_i:
            ref_active[s_i:e_i, ref_idx[t["speaker"]]] = True
        if collar > 0:
            for boundary in (t["start"], t["end"]):
                cs = max(0, min(n_frames, int(round((boundary - collar) / step))))
                ce = max(0, min(n_frames, int(round((boundary + collar) / step))))
                if ce > cs:
                    eval_mask[cs:ce] = False

    for t in valid_hyp:
        s_i = max(0, min(n_frames, int(round(t["start"] / step))))
        e_i = max(0, min(n_frames, int(round(t["end"] / step))))
        if e_i > s_i:
            hyp_active[s_i:e_i, hyp_idx[t["speaker"]]] = True

    ref_eval = ref_active[eval_mask]
    hyp_eval = hyp_active[eval_mask]

    n_r = ref_eval.sum(axis=1)
    n_h = hyp_eval.sum(axis=1)
    total_ref_frames = int(n_r.sum())

    mapping: dict[str, str] = {}
    matched = np.zeros(len(ref_eval), dtype=np.int64)
    if ref_spks and hyp_spks and len(ref_eval) > 0:
        overlap_matrix = ref_eval.astype(np.int64).T @ hyp_eval.astype(np.int64)
        row_ind, col_ind = linear_sum_assignment(-overlap_matrix)
        for r, c in zip(row_ind, col_ind):
            if overlap_matrix[r, c] > 0:
                mapping[ref_spks[r]] = hyp_spks[c]
                matched += (ref_eval[:, r] & hyp_eval[:, c]).astype(np.int64)

    missed_frames = int(np.maximum(0, n_r - n_h).sum())
    fa_frames = int(np.maximum(0, n_h - n_r).sum())
    conf_frames = int((np.minimum(n_r, n_h) - matched).sum())

    total_ref_sec = total_ref_frames * step
    missed_sec = missed_frames * step
    fa_sec = fa_frames * step
    conf_sec = conf_frames * step

    if total_ref_frames == 0:
        der = 1.0 if fa_frames > 0 else 0.0
        missed_rate = 0.0
        fa_rate = 1.0 if fa_frames > 0 else 0.0
        conf_rate = 0.0
    else:
        der = (missed_frames + fa_frames + conf_frames) / total_ref_frames
        missed_rate = missed_frames / total_ref_frames
        fa_rate = fa_frames / total_ref_frames
        conf_rate = conf_frames / total_ref_frames

    return {
        "der": round(der, 6),
        "missed_rate": round(missed_rate, 6),
        "false_alarm_rate": round(fa_rate, 6),
        "confusion_rate": round(conf_rate, 6),
        "total_ref_speech_sec": round(total_ref_sec, 3),
        "missed_speech_sec": round(missed_sec, 3),
        "false_alarm_sec": round(fa_sec, 3),
        "speaker_confusion_sec": round(conf_sec, 3),
        "collar": collar,
        "speaker_mapping": mapping,
        "ref_speakers": ref_spks,
        "hyp_speakers": hyp_spks,
    }


def _group_words_to_turns(
    words: list[dict[str, Any]],
    *,
    turn_pause_split: float = 1.5,
) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    cur_tokens: list[str] = []
    cur_start = 0.0
    cur_end = 0.0
    cur_spk: str | None = None

    def _flush() -> None:
        nonlocal cur_tokens
        if cur_tokens:
            joined = _join_tokens(cur_tokens)
            if joined and cur_end > cur_start:
                turns.append(
                    {
                        "start": round(cur_start, 3),
                        "end": round(cur_end, 3),
                        "speaker": cur_spk,
                        "text": joined,
                    }
                )
            cur_tokens = []

    valid_words = [
        w for w in words if w.get("start") is not None and w.get("end") is not None
    ]
    for w in sorted(valid_words, key=lambda item: (float(item["start"]), float(item["end"]))):
        spk = w.get("speaker")
        txt = _word_text(w)
        if not txt.strip():
            continue
        w_start = float(w["start"])
        w_end = float(w["end"])
        if not cur_tokens:
            cur_start, cur_end, cur_spk = w_start, w_end, spk
            cur_tokens = [txt]
        elif spk == cur_spk and (turn_pause_split <= 0.0 or (w_start - cur_end) < turn_pause_split):
            cur_end = max(cur_end, w_end)
            cur_tokens.append(txt)
        else:
            _flush()
            cur_start, cur_end, cur_spk = w_start, w_end, spk
            cur_tokens = [txt]
    _flush()
    return turns


def _slice_mixed_segments(
    segments: list[dict[str, Any]],
    w_start: float,
    w_end: float,
    *,
    turn_pause_split: float = 1.5,
    use_intersection: bool = False,
) -> list[dict[str, Any]]:
    """Slice mixed word-level ('cohere') and turn-level ('vibevoice') segments to [w_start, w_end]."""
    sliced_turns: list[dict[str, Any]] = []
    cohere_buf: list[dict[str, Any]] = []

    def _flush_cohere() -> None:
        if cohere_buf:
            sliced_turns.extend(_group_words_to_turns(cohere_buf, turn_pause_split=turn_pause_split))
            cohere_buf.clear()

    valid_segments = [
        seg for seg in segments if seg.get("start") is not None and seg.get("end") is not None
    ]
    for seg in sorted(valid_segments, key=lambda s: (float(s["start"]), float(s["end"]))):
        ws = float(seg["start"])
        we = float(seg["end"])
        if use_intersection:
            if not (we > w_start and ws < w_end):
                continue
        else:
            mid = (ws + we) / 2.0
            if not (w_start <= mid <= w_end):
                continue
        clipped_s = max(0.0, ws - w_start)
        clipped_e = max(clipped_s, min(w_end, we) - w_start)
        if clipped_e <= clipped_s:
            continue
        txt = _word_text(seg)
        spk = seg.get("speaker")
        if seg.get("source") == "vibevoice":
            _flush_cohere()
            if txt.strip():
                sliced_turns.append(
                    {
                        "start": round(clipped_s, 3),
                        "end": round(clipped_e, 3),
                        "speaker": str(spk) if spk is not None else None,
                        "text": txt.strip(),
                    }
                )
        else:
            cohere_buf.append(
                {
                    "start": round(clipped_s, 3),
                    "end": round(clipped_e, 3),
                    "speaker": spk,
                    "text": txt,
                }
            )
    _flush_cohere()
    sliced_turns.sort(key=lambda t: (t["start"], t["end"]))
    return sliced_turns


_WORD_LEVEL_BACKENDS = {
    "cohere-nano-senko",
    "cohere-2b-senko",
    "cohere-2b-pyannote",
    "cohere-2b-cuda-senko",
    "cohere-nano-cuda-senko",
    "cohere-2b-vllm-senko",
}


def find_boundary_straddling_turns(
    data: dict[str, Any] | list[dict[str, Any]],
    *,
    window_start: float | None = None,
    window_end: float | None = None,
) -> list[dict[str, Any]]:
    """Return turn-level items that cross window_start or window_end to warn of boundary bias."""
    if window_start is None and window_end is None:
        return []

    if isinstance(data, list):
        candidates = data
    else:
        backend = str(data.get("backend", ""))
        if backend in _WORD_LEVEL_BACKENDS and "segments" in data:
            return []
        if backend == "hybrid-cohere-vibevoice" and "segments" in data:
            candidates = [s for s in data["segments"] if s.get("source") == "vibevoice"]
        else:
            candidates = data.get("turns") if "turns" in data else data.get("segments", [])

    straddling: list[dict[str, Any]] = []
    for item in candidates:
        if item.get("start") is None or item.get("end") is None:
            continue
        txt = str(item.get("text", "")).strip()
        spk = item.get("speaker")
        if spk is None and is_non_speech_event(txt):
            continue
        ts = float(item["start"])
        te = float(item["end"])
        if te <= ts:
            continue
        cross_start = window_start is not None and ts < float(window_start) < te
        cross_end = window_end is not None and ts < float(window_end) < te
        if cross_start or cross_end:
            boundary = "both" if (cross_start and cross_end) else ("start" if cross_start else "end")
            straddling.append(
                {
                    "boundary": boundary,
                    "start": round(ts, 3),
                    "end": round(te, 3),
                    "speaker": str(spk) if spk is not None else None,
                    "chars": count_non_punct_chars(txt),
                }
            )
    return straddling


def _extract_turns(
    data: dict[str, Any] | list[dict[str, Any]],
    *,
    window_start: float | None = None,
    window_end: float | None = None,
    use_intersection: bool = False,
) -> list[dict[str, Any]]:
    if isinstance(data, dict) and data.get("text_only") is True:
        raise ValueError("Cannot extract turns from a text_only prediction")
    has_window = window_start is not None or window_end is not None
    w_start = 0.0 if window_start is None else float(window_start)
    w_end = float("inf") if window_end is None else float(window_end)

    if isinstance(data, list):
        raw_turns = data
        word_segments = None
    else:
        backend = str(data.get("backend", ""))
        word_segments = (
            data.get("segments")
            if (backend in _WORD_LEVEL_BACKENDS or backend == "hybrid-cohere-vibevoice")
            and "segments" in data
            else None
        )
        raw_turns = data.get("turns") if "turns" in data else data.get("segments", [])

    if has_window and word_segments is not None:
        return _slice_mixed_segments(
            word_segments,
            w_start,
            w_end,
            use_intersection=use_intersection,
        )

    out: list[dict[str, Any]] = []
    for item in raw_turns:
        if item.get("start") is None or item.get("end") is None:
            continue
        txt = str(item.get("text", "")).strip()
        spk = item.get("speaker")
        if spk is None and is_non_speech_event(txt):
            continue
        ts = float(item["start"])
        te = float(item["end"])
        if has_window:
            if use_intersection:
                if not (te > w_start and ts < w_end):
                    continue
            else:
                mid = (ts + te) / 2.0
                if not (w_start <= mid <= w_end):
                    continue
            ts = max(0.0, ts - w_start)
            te = min(w_end, te) - w_start
        if te <= ts:
            continue
        out.append(
            {
                "start": round(ts, 3),
                "end": round(te, 3),
                "speaker": str(spk) if spk is not None else None,
                "text": txt,
            }
        )
    out.sort(key=lambda t: (t["start"], t["end"]))
    return out


def load_turns_from_benchmark_json(
    data: dict[str, Any] | list[dict[str, Any]],
    *,
    window_start: float | None = None,
    window_end: float | None = None,
) -> list[dict[str, Any]]:
    """Extract normalized turn dicts for text CER/cpCER (word-sliced when available, else midpoint)."""
    return _extract_turns(
        data,
        window_start=window_start,
        window_end=window_end,
        use_intersection=False,
    )


def load_diarization_turns_from_benchmark_json(
    data: dict[str, Any] | list[dict[str, Any]],
    *,
    window_start: float | None = None,
    window_end: float | None = None,
) -> list[dict[str, Any]]:
    """Extract diarization turns for DER using exact temporal interval intersection."""
    return _extract_turns(
        data,
        window_start=window_start,
        window_end=window_end,
        use_intersection=True,
    )
