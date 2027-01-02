"""Hybrid routing utilities: WAV slicing, CAM++ speaker mapping, and transcript splicing."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.alignment.aligner import _join_tokens, cosine_similarity, is_non_speech_event
from src.asr.cohere_patch import count_non_punct_chars


def slice_wav_segment(src_wav: Path, dst_wav: Path, start_sec: float, end_sec: float) -> float:
    """Slice a 16 kHz mono 16-bit PCM WAV segment to dst_wav and return actual duration."""
    with wave.open(str(src_wav), "rb") as src:
        sr = src.getframerate()
        ch = src.getnchannels()
        sw = src.getsampwidth()
        total_frames = src.getnframes()
        start_frame = max(0, min(total_frames, int(round(start_sec * sr))))
        end_frame = max(start_frame, min(total_frames, int(round(end_sec * sr))))
        src.setpos(start_frame)
        frames = src.readframes(end_frame - start_frame)

    with wave.open(str(dst_wav), "wb") as dst:
        dst.setnchannels(ch)
        dst.setsampwidth(sw)
        dst.setframerate(sr)
        dst.writeframes(frames)

    return (end_frame - start_frame) / float(sr)


def extract_local_centroids_with_senko(
    diarizer: Any,
    wav_path: Path,
    local_turns: list[dict[str, Any]],
    *,
    min_seg_sec: float = 0.4,
    max_chunk_sec: float = 1.5,
) -> dict[str, np.ndarray]:
    """Extract normalized CAM++ voiceprint centroids for each local speaker in a sliced WAV clip."""
    subsegments: list[tuple[float, float]] = []
    subsegment_speakers: list[str] = []

    for turn in local_turns:
        spk = turn.get("speaker")
        text = str(turn.get("text", ""))
        if spk is None or is_non_speech_event(text):
            continue
        t_start = float(turn["start"])
        t_end = float(turn["end"])
        dur = t_end - t_start
        if dur < min_seg_sec:
            continue

        pos = t_start
        while pos + max_chunk_sec < t_end:
            subsegments.append((pos, pos + max_chunk_sec))
            subsegment_speakers.append(str(spk))
            pos += max_chunk_sec
        rem = t_end - pos
        if rem >= min_seg_sec:
            subsegments.append((pos, t_end))
            subsegment_speakers.append(str(spk))
        elif t_end - t_start >= max_chunk_sec:
            subsegments.append((t_end - max_chunk_sec, t_end))
            subsegment_speakers.append(str(spk))

    if not subsegments:
        return {}

    features_flat, frames_per_subseg, offsets, feature_dim = diarizer._extract_fbank_features(
        str(wav_path), subsegments
    )
    embeddings = diarizer._generate_embeddings(
        features_flat,
        [int(x) for x in frames_per_subseg],
        [int(x) for x in offsets],
        feature_dim,
    )

    by_speaker: dict[str, list[np.ndarray]] = {}
    for spk, emb in zip(subsegment_speakers, embeddings):
        by_speaker.setdefault(spk, []).append(np.asarray(emb, dtype=np.float64))

    centroids: dict[str, np.ndarray] = {}
    for spk, vecs in by_speaker.items():
        mean_vec = np.mean(vecs, axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 0:
            centroids[spk] = mean_vec / norm
    return centroids


def map_local_speakers_to_global(
    local_turns: list[dict[str, Any]],
    local_centroids: dict[str, Any],
    global_centroids: dict[str, Any],
    fast_diarization_turns: list[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    """Map local VibeVoice speaker IDs back to global Senko speaker IDs via CAM++ similarity (or overlap fallback)."""
    local_speakers = sorted(
        {
            str(t["speaker"])
            for t in local_turns
            if t.get("speaker") is not None and not is_non_speech_event(str(t.get("text", "")))
        }
    )
    global_speakers = sorted(
        set(global_centroids.keys())
        | {str(t["speaker"]) for t in fast_diarization_turns if t.get("speaker") is not None}
    )

    if not local_speakers or not global_speakers:
        return {}, {}

    score_matrix = np.zeros((len(local_speakers), len(global_speakers)), dtype=np.float64)
    debug_scores: dict[str, dict[str, float]] = {}

    for i, l_spk in enumerate(local_speakers):
        debug_scores[l_spk] = {}
        has_centroid = l_spk in local_centroids and bool(global_centroids)
        if has_centroid:
            for j, g_spk in enumerate(global_speakers):
                if g_spk in global_centroids:
                    sim = cosine_similarity(local_centroids[l_spk], global_centroids[g_spk])
                else:
                    sim = -1.0
                score_matrix[i, j] = sim
                debug_scores[l_spk][g_spk] = round(sim, 4)
        else:
            # Temporal overlap fallback when local turns are too short for CAM++ embeddings.
            l_turns = [t for t in local_turns if str(t.get("speaker")) == l_spk]
            total_l_dur = sum(max(0.0, float(t["end"]) - float(t["start"])) for t in l_turns) or 1.0
            for j, g_spk in enumerate(global_speakers):
                ov = 0.0
                for lt in l_turns:
                    ls, le = float(lt["start"]), float(lt["end"])
                    for gt in fast_diarization_turns:
                        if str(gt.get("speaker")) != g_spk:
                            continue
                        ov += max(0.0, min(le, float(gt["end"])) - max(ls, float(gt["start"])))
                ratio = ov / total_l_dur
                score_matrix[i, j] = ratio
                debug_scores[l_spk][g_spk] = round(ratio, 4)

    mapping: dict[str, str] = {}
    if len(local_speakers) <= len(global_speakers):
        row_ind, col_ind = linear_sum_assignment(-score_matrix)
        for r, c in zip(row_ind, col_ind):
            mapping[local_speakers[r]] = global_speakers[c]
    else:
        for i, l_spk in enumerate(local_speakers):
            best_j = int(np.argmax(score_matrix[i]))
            mapping[l_spk] = global_speakers[best_j]

    return mapping, debug_scores


def compute_vibevoice_max_tokens(clip_duration: float) -> int:
    """Compute a duration-proportional max_tokens cap to prevent VibeVoice repetition loops."""
    return min(4096, max(256, int(round(max(0.0, clip_duration) * 24)) + 128))


def detect_vibevoice_hallucination(
    turns: list[dict[str, Any]],
    clip_duration: float,
    *,
    max_chars_per_sec: float = 14.0,
    min_unique_3gram_ratio: float = 0.35,
    min_chars_for_ngram_check: int = 30,
) -> str | None:
    """Detect repetitive decoding loops or physically impossible speech rates in VibeVoice turns."""
    if not turns:
        return None

    non_punct_chars = sum(count_non_punct_chars(str(t.get("text", ""))) for t in turns)
    if clip_duration > 0.0 and non_punct_chars >= 20 and (non_punct_chars / clip_duration) > max_chars_per_sec:
        return "excessive_char_rate"

    all_norm_parts: list[str] = []
    for t in turns:
        norm = "".join(ch.lower() for ch in str(t.get("text", "")) if ch.isalnum() and ch != "_")
        if norm:
            all_norm_parts.append(norm)
            if len(norm) >= min_chars_for_ngram_check:
                ngrams = {norm[i : i + 3] for i in range(len(norm) - 2)}
                if len(ngrams) / (len(norm) - 2) < min_unique_3gram_ratio:
                    return "repetition_hallucination"

    combined = "".join(all_norm_parts)
    if len(combined) >= min_chars_for_ngram_check:
        ngrams = {combined[i : i + 3] for i in range(len(combined) - 2)}
        if len(ngrams) / (len(combined) - 2) < min_unique_3gram_ratio:
            return "repetition_hallucination"
    return None


def _select_active_windows(
    fallback_windows_data: list[dict[str, Any]],
    *,
    min_override_speakers: int = 2,
) -> list[dict[str, Any]]:
    active_windows: list[dict[str, Any]] = []
    for win in sorted(fallback_windows_data, key=lambda w: float(w["start"])):
        if win.get("reverted_to_fast_path") is True:
            continue
        valid_turns: list[dict[str, Any]] = []
        for t in win.get("mapped_turns", []):
            t_start = round(float(t["start"]), 3)
            t_end = round(float(t["end"]), 3)
            t_text = str(t.get("text", "")).strip()
            if t_end <= t_start or not t_text:
                continue
            valid_turns.append(
                {
                    "start": t_start,
                    "end": t_end,
                    "speaker": t.get("speaker"),
                    "text": t_text,
                    "source": "vibevoice",
                }
            )
        if not valid_turns:
            continue
        override_speakers = {t["speaker"] for t in valid_turns if t.get("speaker") is not None}
        if len(override_speakers) < min_override_speakers:
            continue
        win_dur = max(0.0, float(win["end"]) - float(win["start"]))
        if detect_vibevoice_hallucination(valid_turns, win_dur) is not None:
            continue
        active_windows.append({"start": win["start"], "end": win["end"], "valid_turns": valid_turns})
    return active_windows


def _is_word_in_windows(word: dict[str, Any], active_windows: list[dict[str, Any]]) -> bool:
    mid = (float(word["start"]) + float(word["end"])) / 2.0
    return any(float(w["start"]) <= mid <= float(w["end"]) for w in active_windows)


def splice_hybrid_turns(
    fast_words: list[dict[str, Any]],
    fallback_windows_data: list[dict[str, Any]],
    *,
    turn_pause_split: float = 1.5,
    min_override_speakers: int = 2,
) -> list[dict[str, Any]]:
    """Replace Fast Path words inside valid multi-speaker fallback windows with mapped VibeVoice turns."""
    active_windows = _select_active_windows(
        fallback_windows_data,
        min_override_speakers=min_override_speakers,
    )

    # Split Fast Path words whenever an active fallback window replaces them, speaker changes, or a long pause occurs.
    hybrid_turns: list[dict[str, Any]] = []
    cur_tokens: list[str] = []
    cur_start = 0.0
    cur_end = 0.0
    cur_spk: str | None = None

    def _flush() -> None:
        nonlocal cur_tokens, cur_start, cur_end, cur_spk
        if cur_tokens:
            joined = _join_tokens(cur_tokens)
            if joined:
                hybrid_turns.append(
                    {
                        "start": cur_start,
                        "end": cur_end,
                        "speaker": cur_spk,
                        "text": joined,
                        "source": "cohere",
                    }
                )
            cur_tokens = []

    for w in fast_words:
        if _is_word_in_windows(w, active_windows):
            _flush()
            continue
        spk = w.get("speaker")
        w_start = float(w["start"])
        w_end = float(w["end"])
        if not cur_tokens:
            cur_start = w_start
            cur_end = w_end
            cur_spk = spk
            cur_tokens = [str(w["text"])]
        elif spk == cur_spk and (turn_pause_split <= 0.0 or (w_start - cur_end) < turn_pause_split):
            cur_end = max(cur_end, w_end)
            cur_tokens.append(str(w["text"]))
        else:
            _flush()
            cur_start = w_start
            cur_end = w_end
            cur_spk = spk
            cur_tokens = [str(w["text"])]
    _flush()

    for win in active_windows:
        hybrid_turns.extend(win["valid_turns"])

    hybrid_turns.sort(key=lambda item: (item["start"], item["end"]))
    return hybrid_turns


def build_hybrid_segments(
    fast_words: list[dict[str, Any]],
    fallback_windows_data: list[dict[str, Any]],
    *,
    min_override_speakers: int = 2,
) -> list[dict[str, Any]]:
    """Build mixed-granularity hybrid segments preserving word timestamps outside active windows."""
    active_windows = _select_active_windows(
        fallback_windows_data,
        min_override_speakers=min_override_speakers,
    )
    segments: list[dict[str, Any]] = []
    for w in fast_words:
        if _is_word_in_windows(w, active_windows):
            continue
        txt = str(w.get("text", w.get("word", "")))
        if not txt.strip():
            continue
        segments.append(
            {
                "start": round(float(w["start"]), 3),
                "end": round(float(w["end"]), 3),
                "speaker": w.get("speaker"),
                "text": txt,
                "source": "cohere",
            }
        )
    for win in active_windows:
        segments.extend(win["valid_turns"])
    segments.sort(key=lambda item: (item["start"], item["end"]))
    return segments


def summarize_fallback_windows(
    fallback_windows_data: list[dict[str, Any]],
    audio_duration: float,
) -> dict[str, Any]:
    """Summarize actual fallback adoption rate, effective audio ratio, and discarded compute time."""
    executed = len(fallback_windows_data)
    accepted = [w for w in fallback_windows_data if not w.get("reverted_to_fast_path")]
    reverted = [w for w in fallback_windows_data if w.get("reverted_to_fast_path")]
    effective_sec = sum(float(w.get("duration", 0.0)) for w in accepted)
    discarded_sec = sum(float(w.get("vibevoice_seconds", 0.0)) for w in reverted)
    return {
        "executed_fallback_windows_count": executed,
        "accepted_fallback_windows_count": len(accepted),
        "reverted_fallback_windows_count": len(reverted),
        "fallback_acceptance_rate": round(len(accepted) / executed, 4) if executed > 0 else 0.0,
        "effective_fallback_audio_seconds": round(effective_sec, 3),
        "effective_fallback_ratio": round(effective_sec / audio_duration, 4) if audio_duration > 0 else 0.0,
        "discarded_fallback_seconds": round(discarded_sec, 3),
    }
