"""Lightweight overlap detection via pyannote segmentation and fallback window construction."""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter
from typing import Any

from src.diarization.pyannote_runner import (
    PYANNOTE_COMMUNITY_REPO,
    load_wav_mono_16k,
    resolve_torch_device,
)


def detect_overlaps_pyannote_seg(
    wav_path: Path,
    *,
    device: str = "auto",
    min_overlap_sec: float = 0.25,
) -> dict[str, Any]:
    """Run only pyannote's ~6 MB segmentation head to detect active multi-speaker overlap intervals."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    import numpy as np
    import torch
    from pyannote.audio import Inference
    from pyannote.audio.pipelines.utils import get_model
    from pyannote.audio.pipelines.utils.diarization import SpeakerDiarizationMixin

    t0 = perf_counter()
    model = get_model({"checkpoint": PYANNOTE_COMMUNITY_REPO, "subfolder": "segmentation"})
    target = resolve_torch_device(device)

    seg_duration = float(model.specifications.duration)
    try:
        inference = Inference(
            model,
            duration=seg_duration,
            step=0.1 * seg_duration,
            skip_aggregation=True,
            batch_size=32,
            device=torch.device(target),
        )
        device_used = target
    except Exception:
        if device == "auto" and target != "cpu":
            inference = Inference(
                model,
                duration=seg_duration,
                step=0.1 * seg_duration,
                skip_aggregation=True,
                batch_size=32,
                device=torch.device("cpu"),
            )
            device_used = "cpu"
        else:
            raise
    setup_seconds = perf_counter() - t0

    t1 = perf_counter()
    samples = load_wav_mono_16k(wav_path)
    waveform = torch.from_numpy(samples).unsqueeze(0)
    audio_input = {"waveform": waveform, "sample_rate": 16000}
    try:
        segmentations = inference(audio_input)
    except Exception:
        if device == "auto" and device_used != "cpu":
            inference = Inference(
                model,
                duration=seg_duration,
                step=0.1 * seg_duration,
                skip_aggregation=True,
                batch_size=32,
                device=torch.device("cpu"),
            )
            device_used = "cpu"
            segmentations = inference(audio_input)
        else:
            raise

    count = SpeakerDiarizationMixin.speaker_count(
        segmentations,
        model.receptive_field,
        warm_up=(0.0, 0.0),
    )
    detection_seconds = perf_counter() - t1

    is_overlap = np.asarray(count.data[:, 0] >= 2, dtype=bool)
    sw = count.sliding_window
    intervals: list[dict[str, float]] = []
    start_idx: int | None = None
    for idx, active in enumerate(is_overlap):
        if active and start_idx is None:
            start_idx = idx
        elif not active and start_idx is not None:
            s_t = max(0.0, float(sw[start_idx].start))
            e_t = float(sw[idx - 1].end)
            if e_t - s_t >= min_overlap_sec:
                intervals.append({"start": round(s_t, 3), "end": round(e_t, 3)})
            start_idx = None
    if start_idx is not None and len(is_overlap) > 0:
        s_t = max(0.0, float(sw[start_idx].start))
        e_t = float(sw[len(is_overlap) - 1].end)
        if e_t - s_t >= min_overlap_sec:
            intervals.append({"start": round(s_t, 3), "end": round(e_t, 3)})

    total_overlap = round(sum(item["end"] - item["start"] for item in intervals), 3)
    return {
        "device_used": device_used,
        "setup_seconds": setup_seconds,
        "detection_seconds": detection_seconds,
        "overlap_intervals": intervals,
        "total_overlap_seconds": total_overlap,
    }


def _snap_edge_to_word_pause(
    target: float,
    words: list[dict[str, Any]],
    *,
    is_start: bool,
    snap_tolerance: float,
    pause_gap: float,
) -> float:
    if not words:
        return target

    # Prefer midpoints of clear pauses between adjacent words within ±snap_tolerance.
    best_pause_pos: float | None = None
    best_pause_dist = snap_tolerance + 1e-9
    for idx in range(len(words) - 1):
        w_end = float(words[idx]["end"])
        w_next_start = float(words[idx + 1]["start"])
        if w_next_start - w_end >= pause_gap:
            mid = (w_end + w_next_start) / 2.0
            dist = abs(mid - target)
            if dist <= snap_tolerance and dist < best_pause_dist:
                best_pause_dist = dist
                best_pause_pos = mid
    if best_pause_pos is not None:
        return round(best_pause_pos, 3)

    # Otherwise snap to the nearest non-overlapping word boundary within ±snap_tolerance.
    best_edge: float | None = None
    best_edge_dist = snap_tolerance + 1e-9
    for w in words:
        edge = float(w["start"]) if is_start else float(w["end"])
        dist = abs(edge - target)
        if dist <= snap_tolerance and dist < best_edge_dist:
            best_edge_dist = dist
            best_edge = edge
    return round(best_edge, 3) if best_edge is not None else round(target, 3)


def build_fallback_windows(
    overlap_intervals: list[dict[str, float]],
    audio_duration: float,
    words: list[dict[str, Any]],
    *,
    pad_seconds: float = 4.0,
    merge_gap: float = 4.0,
    snap_tolerance: float = 1.5,
    pause_gap: float = 0.15,
    min_window_overlap_sec: float = 0.0,
    max_window_seconds: float = 60.0,
) -> list[dict[str, Any]]:
    """Expand overlap intervals with context padding, merge nearby windows, cap length, and snap edges."""
    if not overlap_intervals:
        return []

    if not max_window_seconds > 0:
        raise ValueError("max_window_seconds must be positive")
    sorted_overlaps = sorted(overlap_intervals, key=lambda x: (x["start"], x["end"]))
    expanded: list[dict[str, Any]] = []
    for item in sorted_overlaps:
        ov_s = float(item["start"])
        ov_e = float(item["end"])
        ov_dur = max(0.0, ov_e - ov_s)
        s = max(0.0, ov_s - pad_seconds)
        e = min(audio_duration, ov_e + pad_seconds)
        if (
            expanded
            and s - expanded[-1]["end"] <= merge_gap
            and max(expanded[-1]["end"], e) - expanded[-1]["start"] <= max_window_seconds
        ):
            expanded[-1]["end"] = max(expanded[-1]["end"], e)
            expanded[-1]["overlap_count"] += 1
            expanded[-1]["overlap_seconds"] += ov_dur
        else:
            expanded.append(
                {"start": s, "end": e, "overlap_count": 1, "overlap_seconds": ov_dur}
            )

    snapped: list[dict[str, Any]] = []
    for win in expanded:
        if win["overlap_seconds"] < min_window_overlap_sec:
            continue
        s = _snap_edge_to_word_pause(
            win["start"], words, is_start=True, snap_tolerance=snap_tolerance, pause_gap=pause_gap
        )
        e = _snap_edge_to_word_pause(
            win["end"], words, is_start=False, snap_tolerance=snap_tolerance, pause_gap=pause_gap
        )
        s = max(0.0, s)
        e = min(audio_duration, e)
        if e <= s:
            s = max(0.0, round(win["start"], 3))
            e = min(audio_duration, round(win["end"], 3))

        # If the union cannot fit, split only the suffix not already covered.
        cur_s = s
        if (
            snapped and s < snapped[-1]["end"] and e > s
            and max(snapped[-1]["end"], e) - snapped[-1]["start"] > max_window_seconds
        ):
            cur_s = min(e, snapped[-1]["end"])
            # Credit the covered prefix using the same proportional split as the suffix.
            snapped[-1]["overlap_seconds"] += win["overlap_seconds"] * ((cur_s - s) / (e - s))
        while cur_s < e:
            if e - cur_s <= max_window_seconds:
                sub_e = e
            else:
                sub_e = _snap_edge_to_word_pause(
                    cur_s + max_window_seconds,
                    words,
                    is_start=False,
                    snap_tolerance=min(snap_tolerance, max_window_seconds * 0.25),
                    pause_gap=pause_gap,
                )
                cap = cur_s + max_window_seconds
                sub_e = min(e, cap, max(cur_s + 1.0, sub_e))
                if sub_e <= cur_s:
                    raise ValueError("max_window_seconds is too small to advance")
            chunk_ov = win["overlap_seconds"] * ((sub_e - cur_s) / (e - s))
            if (
                snapped
                and cur_s <= snapped[-1]["end"]
                and max(snapped[-1]["end"], sub_e) - snapped[-1]["start"] <= max_window_seconds
            ):
                snapped[-1]["end"] = max(snapped[-1]["end"], sub_e)
                snapped[-1]["overlap_count"] += win["overlap_count"]
                snapped[-1]["overlap_seconds"] += chunk_ov
            else:
                if snapped:
                    cur_s = max(cur_s, snapped[-1]["end"])
                snapped.append(
                    {
                        "start": cur_s,
                        "end": sub_e,
                        "overlap_count": win["overlap_count"],
                        "overlap_seconds": chunk_ov,
                    }
                )
            if sub_e >= e:
                break
            cur_s = sub_e

    for win in snapped:
        win["overlap_seconds"] = round(win["overlap_seconds"], 3)
        win["duration"] = round(win["end"] - win["start"], 3)
    return snapped


def enforce_fallback_budget(
    windows: list[dict[str, Any]],
    audio_duration: float,
    *,
    max_fallback_ratio: float = 0.35,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select the highest-severity fallback windows within max_fallback_ratio of audio_duration."""
    if not windows or audio_duration <= 0.0 or max_fallback_ratio >= 1.0:
        return list(windows), []
    if max_fallback_ratio <= 0.0:
        return [], list(windows)

    budget = audio_duration * max_fallback_ratio
    total_dur = sum(float(w["duration"]) for w in windows)
    if total_dur <= budget + 1e-9:
        return list(windows), []

    ranked = sorted(
        windows,
        key=lambda w: (
            -float(w.get("overlap_seconds", 0.0)),
            -(float(w.get("overlap_seconds", 0.0)) / max(1e-6, float(w["duration"]))),
            float(w["start"]),
        ),
    )
    selected: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    used = 0.0
    for win in ranked:
        dur = float(win["duration"])
        if used + dur <= budget + 1e-9:
            selected.append(win)
            used += dur
        else:
            dropped.append(win)

    selected.sort(key=lambda w: (float(w["start"]), float(w["end"])))
    dropped.sort(key=lambda w: (float(w["start"]), float(w["end"])))
    return selected, dropped
