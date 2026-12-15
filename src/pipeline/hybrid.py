"""Hybrid Fast Path + VibeVoice overlap refinement pipeline."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

from src.asr.cohere_guard import GuardThresholds
from src.asr.cohere_patch import count_non_punct_chars
from src.asr.vibevoice_mlx import load_vibevoice_mlx_model, transcribe_vibevoice_mlx
from src.diarization.pyannote_runner import PYANNOTE_COMMUNITY_REPO
from src.pipeline.fast import (
    MODELS,
    get_peak_mlx_bytes,
    run_cohere_senko_core,
    safe_package_version,
)
from src.routing.hybrid_router import (
    build_hybrid_segments,
    compute_vibevoice_max_tokens,
    detect_vibevoice_hallucination,
    extract_local_centroids_with_senko,
    map_local_speakers_to_global,
    slice_wav_segment,
    splice_hybrid_turns,
    summarize_fallback_windows,
)
from src.routing.overlap_detector import (
    build_fallback_windows,
    detect_overlaps_pyannote_seg,
    enforce_fallback_budget,
)

DEFAULT_HYBRID_MER_COS = 0.81
DEFAULT_OVERLAP_MIN_SEC = 0.5
DEFAULT_FALLBACK_PAD_SEC = 3.0
DEFAULT_FALLBACK_MERGE_GAP = 4.0
DEFAULT_MIN_WINDOW_OVERLAP_SEC = 1.0
DEFAULT_MAX_WINDOW_SECONDS = 60.0
DEFAULT_MAX_FALLBACK_RATIO = 0.25


def run_hybrid_cohere_vibevoice(
    audio: Path,
    *,
    audio_duration: float,
    transcript_mode: str,
    senko_segments: str,
    senko_mer_cos: float | None,
    senko_device: str = "auto",
    pyannote_device: str,
    overlap_min_sec: float,
    fallback_pad_sec: float,
    fallback_merge_gap: float,
    min_window_overlap_sec: float,
    max_window_seconds: float,
    max_fallback_ratio: float,
    local_files_only: bool,
    cohere_guard: GuardThresholds | None = None,
) -> dict[str, Any]:
    """Run Fast Path Cohere 2B + Senko, then refine active overlaps with VibeVoice + CAM++ mapping."""
    cohere_repo, _ = MODELS["cohere-2b-senko"]
    vv_repo, vv_rev = MODELS["vibevoice"]
    effective_mer_cos = DEFAULT_HYBRID_MER_COS if senko_mer_cos is None else senko_mer_cos

    fast_res, diarizer, selected_turns, global_centroids = run_cohere_senko_core(
        audio,
        backend="cohere-2b-senko",
        transcript_mode=transcript_mode,
        senko_segments=senko_segments,
        senko_mer_cos=effective_mer_cos,
        local_files_only=local_files_only,
        senko_device=senko_device,
        free_asr_model=True,
        cohere_guard=cohere_guard,
    )
    resolved_cohere_rev = fast_res["models"][cohere_repo]
    asr_setup_seconds = fast_res["asr_setup_seconds"]
    diarizer_setup_seconds = fast_res["diarizer_setup_seconds"]
    asr_seconds = fast_res["asr_seconds"]
    diarization_seconds = fast_res["diarization_seconds"]
    alignment_seconds = fast_res["alignment_seconds"]
    fast_words = fast_res["segments"]
    asr_chars = fast_res["asr_non_punct_chars"]
    aligned_chars = fast_res["aligned_non_punct_chars"]

    # Lightweight pyannote segmentation-only overlap detection
    overlap_res = detect_overlaps_pyannote_seg(
        audio,
        device=pyannote_device,
        min_overlap_sec=overlap_min_sec,
    )
    overlap_setup_seconds = overlap_res["setup_seconds"]
    overlap_detection_seconds = overlap_res["detection_seconds"]
    overlap_intervals = overlap_res["overlap_intervals"]

    candidate_windows = build_fallback_windows(
        overlap_intervals,
        audio_duration,
        fast_words,
        pad_seconds=fallback_pad_sec,
        merge_gap=fallback_merge_gap,
        min_window_overlap_sec=min_window_overlap_sec,
        max_window_seconds=max_window_seconds,
    )
    candidate_fallback_audio_seconds = round(sum(w["duration"] for w in candidate_windows), 3)
    candidate_fallback_ratio = (
        round(candidate_fallback_audio_seconds / audio_duration, 4) if audio_duration > 0 else 0.0
    )
    fallback_windows, dropped_windows = enforce_fallback_budget(
        candidate_windows,
        audio_duration,
        max_fallback_ratio=max_fallback_ratio,
    )
    budget_capped = len(dropped_windows) > 0
    fallback_audio_seconds = round(sum(w["duration"] for w in fallback_windows), 3)
    fallback_ratio = round(fallback_audio_seconds / audio_duration, 4) if audio_duration > 0 else 0.0
    if budget_capped:
        print(
            f"INFO: candidate_fallback_ratio={candidate_fallback_ratio:.2%} capped to "
            f"fallback_ratio={fallback_ratio:.2%} (max_fallback_ratio={max_fallback_ratio:.2%}, "
            f"dropped_windows={len(dropped_windows)})",
            file=sys.stderr,
        )

    # Slow Path: VibeVoice 4-bit on fallback windows + CAM++ mapping
    vibevoice_setup_seconds = 0.0
    fallback_vibevoice_seconds = 0.0
    fallback_mapping_seconds = 0.0
    fallback_windows_data: list[dict[str, Any]] = []

    if fallback_windows:
        vv_model, resolved_vv_rev, vibevoice_setup_seconds = load_vibevoice_mlx_model(
            vv_repo,
            vv_rev,
            local_files_only=local_files_only,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for idx, win in enumerate(fallback_windows):
                clip_path = tmp_root / f"fallback_{idx:03d}.wav"
                actual_clip_dur = slice_wav_segment(audio, clip_path, win["start"], win["end"])
                clip_max_tokens = compute_vibevoice_max_tokens(actual_clip_dur)

                vv_out = transcribe_vibevoice_mlx(
                    vv_model,
                    clip_path,
                    max_tokens=clip_max_tokens,
                    clip_duration=actual_clip_dur,
                    window_offset=win["start"],
                )
                vv_elapsed = vv_out["inference_seconds"]
                fallback_vibevoice_seconds += vv_elapsed

                t_map = perf_counter()
                clip_local_turns = vv_out["clip_local_turns"]
                global_local_turns = vv_out["segments"]
                local_centroids = extract_local_centroids_with_senko(
                    diarizer, clip_path, clip_local_turns
                )
                mapping, map_scores = map_local_speakers_to_global(
                    global_local_turns, local_centroids, global_centroids, selected_turns
                )
                mapped_turns = []
                for lt in global_local_turns:
                    orig_spk = lt["speaker"]
                    mapped_spk = mapping.get(orig_spk) if orig_spk is not None else None
                    mapped_turns.append(
                        {
                            "start": lt["start"],
                            "end": lt["end"],
                            "speaker": mapped_spk,
                            "local_speaker": orig_spk,
                            "text": lt["text"],
                        }
                    )
                fallback_mapping_seconds += perf_counter() - t_map

                mapped_speakers = {t["speaker"] for t in mapped_turns if t.get("speaker") is not None}
                hallucination_reason = detect_vibevoice_hallucination(mapped_turns, actual_clip_dur)
                if not mapped_turns:
                    revert_reason: str | None = "empty"
                elif hallucination_reason is not None:
                    revert_reason = hallucination_reason
                elif len(mapped_speakers) < 2:
                    revert_reason = "single_speaker"
                else:
                    revert_reason = None

                fallback_windows_data.append(
                    {
                        **win,
                        "max_tokens": clip_max_tokens,
                        "vibevoice_seconds": round(vv_elapsed, 3),
                        "revert_reason": revert_reason,
                        "reverted_to_fast_path": revert_reason is not None,
                        "speaker_mapping": mapping,
                        "mapping_scores": map_scores,
                        "mapped_turns": mapped_turns,
                    }
                )
    else:
        resolved_vv_rev = vv_rev

    t_splice = perf_counter()
    hybrid_turns = splice_hybrid_turns(fast_words, fallback_windows_data)
    hybrid_segments = build_hybrid_segments(fast_words, fallback_windows_data)
    splice_seconds = perf_counter() - t_splice

    fast_path_char_retention_ratio = fast_res["char_retention_ratio"]
    hybrid_non_punct_chars = sum(count_non_punct_chars(t["text"]) for t in hybrid_turns)
    hybrid_vs_fast_char_ratio = (
        round(hybrid_non_punct_chars / asr_chars, 4) if asr_chars > 0 else 1.0
    )
    fb_summary = summarize_fallback_windows(fallback_windows_data, audio_duration)

    setup_seconds = (
        asr_setup_seconds + diarizer_setup_seconds + overlap_setup_seconds + vibevoice_setup_seconds
    )
    processing_seconds = (
        asr_seconds
        + diarization_seconds
        + alignment_seconds
        + overlap_detection_seconds
        + fallback_vibevoice_seconds
        + fallback_mapping_seconds
        + splice_seconds
    )

    pyannote_ver = safe_package_version("pyannote-audio")
    speakers = sorted({t["speaker"] for t in hybrid_turns if t.get("speaker") is not None})
    result = {
        "models": {
            cohere_repo: resolved_cohere_rev,
            "senko": fast_res["models"]["senko"],
            f"{PYANNOTE_COMMUNITY_REPO}/segmentation": f"pyannote-audio=={pyannote_ver}",
            vv_repo: resolved_vv_rev,
        },
        "transcript_mode": transcript_mode,
        "senko_device_used": fast_res["senko_device_used"],
        "senko_segments_mode": senko_segments,
        "senko_mer_cos": effective_mer_cos,
        "overlap_device_used": overlap_res["device_used"],
        "overlap_min_sec": overlap_min_sec,
        "fallback_pad_sec": fallback_pad_sec,
        "fallback_merge_gap": fallback_merge_gap,
        "min_window_overlap_sec": min_window_overlap_sec,
        "max_window_seconds": max_window_seconds,
        "max_fallback_ratio": max_fallback_ratio,
        "asr_setup_seconds": asr_setup_seconds,
        "diarizer_setup_seconds": diarizer_setup_seconds,
        "overlap_setup_seconds": overlap_setup_seconds,
        "vibevoice_setup_seconds": vibevoice_setup_seconds,
        "setup_seconds": setup_seconds,
        "asr_seconds": asr_seconds,
        "diarization_seconds": diarization_seconds,
        "alignment_seconds": alignment_seconds,
        "overlap_detection_seconds": overlap_detection_seconds,
        "fallback_vibevoice_seconds": fallback_vibevoice_seconds,
        "fallback_mapping_seconds": fallback_mapping_seconds,
        "splice_seconds": splice_seconds,
        "processing_seconds": processing_seconds,
        "peak_mlx_bytes": get_peak_mlx_bytes(),
        "asr_non_punct_chars": asr_chars,
        "aligned_non_punct_chars": aligned_chars,
        "fast_path_char_retention_ratio": fast_path_char_retention_ratio,
        "hybrid_non_punct_chars": hybrid_non_punct_chars,
        "hybrid_vs_fast_char_ratio": hybrid_vs_fast_char_ratio,
        "char_retention_ratio": hybrid_vs_fast_char_ratio,
        "alignment_fallback_count": fast_res["alignment_fallback_count"],
        "alignment_fallback_chunks": fast_res["alignment_fallback_chunks"],
        "candidate_fallback_windows_count": len(candidate_windows),
        "candidate_fallback_ratio": candidate_fallback_ratio,
        "budget_capped": budget_capped,
        **fb_summary,
        "dropped_fallback_windows": [
            {
                "start": w["start"],
                "end": w["end"],
                "duration": w["duration"],
                "overlap_seconds": w["overlap_seconds"],
            }
            for w in dropped_windows
        ],
        "fallback_audio_seconds": fallback_audio_seconds,
        "fallback_ratio": fallback_ratio,
        "speaker_count": len(speakers),
        "speakers": speakers,
        "unassigned_words": fast_res["unassigned_words"],
        "overlap_intervals": overlap_intervals,
        "total_overlap_seconds": overlap_res["total_overlap_seconds"],
        "fallback_windows": fallback_windows_data,
        "fast_path_turns": fast_res["turns"],
        "segments": hybrid_segments,
        "turns": hybrid_turns,
        "fast_path_text": fast_res["text"],
    }
    if "cohere_guard" in fast_res:
        # The guard already ran on the Fast Path before any VibeVoice window was cut from it.
        result["cohere_guard"] = fast_res["cohere_guard"]
    return result
