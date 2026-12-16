"""AISHELL-4 TextGrid / RTTM parser and Ground Truth windowing utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

INLINE_ANNOTATION_TAG_RE = re.compile(r"<[^>]+>")


def clean_aishell4_text(text: str) -> str:
    """Strip Praat/AISHELL-4 inline non-speech markers such as <sil>, <%>, <noise>."""
    cleaned = INLINE_ANNOTATION_TAG_RE.sub("", text)
    return " ".join(cleaned.split()).strip()


def parse_textgrid(source: Path | str) -> dict[str, Any]:
    """Parse a Praat TextGrid (long or short ooTextFile) into sorted speech turns."""
    raw = source.read_text(encoding="utf-8") if isinstance(source, Path) else str(source)
    lines = [line.strip() for line in raw.splitlines() if line.strip()]

    # Detect long format ("item [1]:") vs short format
    is_long = any("item [" in line or "intervals [" in line or "xmin =" in line for line in lines)
    if is_long:
        return _parse_textgrid_long(lines)
    return _parse_textgrid_short(lines)


def _unquote(token: str) -> str:
    token = token.strip()
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        return token[1:-1].replace('""', '"')
    return token


def _parse_textgrid_long(lines: list[str]) -> dict[str, Any]:
    xmax_total = 0.0
    turns: list[dict[str, Any]] = []
    speakers_seen: list[str] = []

    current_tier_class: str | None = None
    current_speaker: str | None = None
    cur_start: float | None = None
    cur_end: float | None = None

    for line in lines:
        if current_speaker is None and line.startswith("xmax ="):
            xmax_total = max(xmax_total, float(line.split("=", 1)[1].strip()))
            continue
        if line.startswith("item [") and line.endswith("]:"):
            current_tier_class = None
            current_speaker = None
            cur_start = None
            cur_end = None
            continue
        if line.startswith("class ="):
            current_tier_class = _unquote(line.split("=", 1)[1])
            continue
        if line.startswith("name ="):
            current_speaker = _unquote(line.split("=", 1)[1])
            if current_speaker and current_speaker not in speakers_seen:
                speakers_seen.append(current_speaker)
            continue
        if current_tier_class not in (None, "IntervalTier"):
            continue
        if line.startswith("intervals [") and line.endswith("]:"):
            cur_start = None
            cur_end = None
            continue
        if line.startswith("xmin ="):
            val = float(line.split("=", 1)[1].strip())
            if current_speaker is not None:
                cur_start = val
            continue
        if line.startswith("xmax ="):
            val = float(line.split("=", 1)[1].strip())
            if current_speaker is not None:
                cur_end = val
            xmax_total = max(xmax_total, val)
            continue
        if line.startswith("text =") and current_speaker is not None:
            raw_text = _unquote(line.split("=", 1)[1])
            cleaned = clean_aishell4_text(raw_text)
            if cleaned and cur_start is not None and cur_end is not None and cur_end > cur_start:
                turns.append(
                    {
                        "start": round(cur_start, 4),
                        "end": round(cur_end, 4),
                        "speaker": current_speaker,
                        "text": cleaned,
                    }
                )
            cur_start = None
            cur_end = None

    turns.sort(key=lambda t: (t["start"], t["end"], t["speaker"]))
    return {
        "duration": xmax_total,
        "speakers": sorted({t["speaker"] for t in turns} or set(speakers_seen)),
        "turns": turns,
    }


def _parse_textgrid_short(lines: list[str]) -> dict[str, Any]:
    # Short ooTextFile format: header, xmin, xmax, <exists>, size, then per-tier fields.
    idx = 0
    while idx < len(lines) and not _looks_float(lines[idx]):
        idx += 1
    if idx + 1 >= len(lines):
        raise ValueError("Invalid short TextGrid header")
    _xmin_total = float(lines[idx])
    xmax_total = float(lines[idx + 1])
    idx += 2
    if idx < len(lines) and lines[idx].startswith("<"):
        idx += 1
    num_tiers = int(float(lines[idx]))
    idx += 1

    turns: list[dict[str, Any]] = []
    speakers_seen: list[str] = []
    for _ in range(num_tiers):
        if idx >= len(lines):
            break
        tier_class = _unquote(lines[idx])
        speaker = _unquote(lines[idx + 1])
        _t_xmin = float(lines[idx + 2])
        _t_xmax = float(lines[idx + 3])
        n_intervals = int(float(lines[idx + 4]))
        idx += 5
        if speaker and speaker not in speakers_seen:
            speakers_seen.append(speaker)
        for _iv in range(n_intervals):
            iv_start = float(lines[idx])
            iv_end = float(lines[idx + 1])
            iv_text = _unquote(lines[idx + 2])
            idx += 3
            if tier_class != "IntervalTier":
                continue
            cleaned = clean_aishell4_text(iv_text)
            if cleaned and iv_end > iv_start:
                turns.append(
                    {
                        "start": round(iv_start, 4),
                        "end": round(iv_end, 4),
                        "speaker": speaker,
                        "text": cleaned,
                    }
                )

    turns.sort(key=lambda t: (t["start"], t["end"], t["speaker"]))
    return {
        "duration": xmax_total,
        "speakers": sorted({t["speaker"] for t in turns} or set(speakers_seen)),
        "turns": turns,
    }


def _looks_float(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def parse_rttm(source: Path | str) -> list[dict[str, Any]]:
    """Parse an RTTM file into sorted diarization turn dicts."""
    raw = source.read_text(encoding="utf-8") if isinstance(source, Path) else str(source)
    turns: list[dict[str, Any]] = []
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) < 8 or parts[0] != "SPEAKER":
            continue
        start = float(parts[3])
        dur = float(parts[4])
        speaker = str(parts[7])
        if dur > 0:
            turns.append(
                {
                    "start": round(start, 4),
                    "end": round(start + dur, 4),
                    "speaker": speaker,
                }
            )
    turns.sort(key=lambda t: (t["start"], t["end"], t["speaker"]))
    return turns


def compute_overlap_stats(turns: list[dict[str, Any]], total_duration: float) -> dict[str, float]:
    """Compute total multi-speaker overlap seconds and ratio via sweep-line events."""
    events: list[tuple[float, int]] = []
    for t in turns:
        s = float(t["start"])
        e = float(t["end"])
        if e > s:
            events.append((s, 1))
            events.append((e, -1))
    events.sort(key=lambda item: (item[0], item[1]))

    active = 0
    prev_t: float | None = None
    overlap_seconds = 0.0
    speech_seconds = 0.0
    for ts, delta in events:
        if prev_t is not None and ts > prev_t:
            dt = ts - prev_t
            if active >= 1:
                speech_seconds += dt
            if active >= 2:
                overlap_seconds += dt
        active += delta
        prev_t = ts

    return {
        "speech_seconds": round(speech_seconds, 3),
        "overlap_seconds": round(overlap_seconds, 3),
        "overlap_ratio": round(overlap_seconds / total_duration, 4) if total_duration > 0 else 0.0,
    }


def crop_turns_to_window(
    turns: list[dict[str, Any]],
    window_start: float,
    window_end: float,
) -> list[dict[str, Any]]:
    """Clip turns to [window_start, window_end] and rebase timestamps to 0.0."""
    if window_end <= window_start:
        raise ValueError("window_end must exceed window_start")
    cropped: list[dict[str, Any]] = []
    for t in turns:
        s = max(window_start, float(t["start"]))
        e = min(window_end, float(t["end"]))
        if e <= s:
            continue
        item: dict[str, Any] = {
            "start": round(s - window_start, 4),
            "end": round(e - window_start, 4),
            "speaker": str(t["speaker"]),
        }
        if "text" in t:
            item["text"] = str(t["text"])
        cropped.append(item)
    cropped.sort(key=lambda item: (item["start"], item["end"], item["speaker"]))
    return cropped


def find_densest_overlap_window(
    turns: list[dict[str, Any]],
    total_duration: float,
    *,
    window_seconds: float = 180.0,
    step_seconds: float = 15.0,
) -> tuple[float, float, dict[str, float]]:
    """Find the [start, end] natural window with maximum multi-speaker overlap duration."""
    if total_duration <= window_seconds:
        stats = compute_overlap_stats(crop_turns_to_window(turns, 0.0, total_duration), total_duration)
        return 0.0, round(total_duration, 3), stats

    best_start = 0.0
    best_stats = {"overlap_seconds": -1.0, "overlap_ratio": 0.0, "speech_seconds": 0.0}
    pos = 0.0
    while pos + window_seconds <= total_duration + 1e-6:
        end = min(total_duration, pos + window_seconds)
        cropped = crop_turns_to_window(turns, pos, end)
        stats = compute_overlap_stats(cropped, end - pos)
        if stats["overlap_seconds"] > best_stats["overlap_seconds"]:
            best_stats = stats
            best_start = pos
        pos += step_seconds

    return round(best_start, 3), round(min(total_duration, best_start + window_seconds), 3), best_stats


DURATION_TOLERANCE_SECONDS = 0.01


def gt_pairing_problems(
    gt_payload: dict[str, Any], *, audio_filename: str, audio_seconds: float
) -> list[str]:
    """How a GT payload disagrees with the audio file it is paired with (file name and duration).

    Returns an empty list when they agree or when the GT does not record the field.
    """
    problems: list[str] = []
    expected_name = gt_payload.get("audio")
    if expected_name and expected_name != audio_filename:
        problems.append(f"GT was built for {expected_name!r}, not {audio_filename!r}")
    expected_seconds = gt_payload.get("audio_seconds")
    if isinstance(expected_seconds, (int, float)) and not isinstance(expected_seconds, bool):
        if abs(float(expected_seconds) - audio_seconds) > DURATION_TOLERANCE_SECONDS:
            problems.append(f"GT covers {expected_seconds}s of audio, which lasts {audio_seconds:.3f}s")
    return problems


def build_aishell4_gt_payload(
    *,
    slice_name: str,
    audio_filename: str,
    duration: float,
    turns: list[dict[str, Any]],
    session_ids: list[str],
    channel: int,
    window_start: float,
    window_end: float,
    synthetic_concat: bool,
    purpose: str,
    source_urls: dict[str, str],
) -> dict[str, Any]:
    """Build a Ground Truth JSON payload compatible with scripts/score.py."""
    speakers = sorted({t["speaker"] for t in turns if t.get("speaker") is not None})
    overlap_stats = compute_overlap_stats(turns, duration)
    return {
        "slice_name": slice_name,
        "source_dataset": "AISHELL/AISHELL-4",
        "source_urls": source_urls,
        "license": "Apache-2.0 (HF) / CC BY-SA 4.0 (OpenSLR 111)",
        "audio": audio_filename,
        "session_ids": session_ids,
        "channel": channel,
        "window_start": window_start,
        "window_end": window_end,
        "audio_seconds": round(duration, 4),
        "synthetic_concat": synthetic_concat,
        "purpose": purpose,
        "speaker_count": len(speakers),
        "speakers": speakers,
        **overlap_stats,
        "turns": turns,
    }
