"""Run an offline Apple Silicon ASR benchmark on a 16 kHz mono WAV."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import tempfile
import wave
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.alignment.aligner import (
    align_words_to_turns,
    compute_centroid_similarity,
    is_non_speech_event,
)
from src.asr.cohere_patch import (
    apply_cohere_alignment_patch,
    count_non_punct_chars,
    get_alignment_fallbacks,
    reset_alignment_fallbacks,
)
from src.diarization.pyannote_runner import (
    PYANNOTE_COMMUNITY_REPO,
    load_pyannote_pipeline,
    run_pyannote_diarization,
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

def default_hf_home() -> str:
    """Resolve the default portable Hugging Face cache directory."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return str(Path(os.path.expanduser(xdg_cache)) / "huggingface")
    return str(Path.home() / ".cache" / "huggingface")


def _parse_dotenv_value(raw_val: str) -> str:
    """Parse a single .env value, supporting quotes, unquoted inline comments, and leading tilde."""
    val = raw_val.strip()
    if not val or val.startswith("#"):
        return ""
    if val[0] in ("'", '"'):
        quote = val[0]
        end_idx = val.find(quote, 1)
        val = val[1:end_idx] if end_idx != -1 else val[1:]
    else:
        for idx, ch in enumerate(val):
            if ch == "#" and idx > 0 and val[idx - 1].isspace():
                val = val[:idx].strip()
                break
    val = val.strip()
    if val == "~" or val.startswith(("~/", "~\\")):
        val = os.path.expanduser(val)
    return val


def load_dotenv(dotenv_path: Path | None = None) -> dict[str, str]:
    """Load optional KEY=VALUE entries from a local .env file without overriding existing env vars."""
    path = dotenv_path or (REPO_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = _parse_dotenv_value(raw_val)
        if key and val:
            os.environ.setdefault(key, val)
            loaded[key] = os.environ[key]
    return loaded
DEFAULT_HYBRID_MER_COS = 0.81
DEFAULT_OVERLAP_MIN_SEC = 0.5
DEFAULT_FALLBACK_PAD_SEC = 3.0
DEFAULT_FALLBACK_MERGE_GAP = 4.0
DEFAULT_MIN_WINDOW_OVERLAP_SEC = 1.0
DEFAULT_MAX_WINDOW_SECONDS = 60.0
DEFAULT_MAX_FALLBACK_RATIO = 0.25

MODELS: dict[str, tuple[str, str | None]] = {
    "vibevoice": (
        "mlx-community/VibeVoice-ASR-4bit",
        "a1a15cb6c7b70f76b588af7e12f6fab34d5ab654",
    ),
    "cohere-nano-senko": (
        "mlx-community/cohere-transcribe-2.0-nano-6bit",
        "bcfe9cf6e6e81ee292267957db51aca8709ed5f6",
    ),
    "cohere-2b-senko": (
        "mlx-community/cohere-transcribe-2.0-6bit",
        "5084d9c8cb806833dbd92568fb333dfb12a4c49a",
    ),
    "cohere-2b-pyannote": (
        "mlx-community/cohere-transcribe-2.0-6bit",
        "5084d9c8cb806833dbd92568fb333dfb12a4c49a",
    ),
    "hybrid-cohere-vibevoice": (
        "mlx-community/cohere-transcribe-2.0-6bit",
        "5084d9c8cb806833dbd92568fb333dfb12a4c49a",
    ),
}


def local_snapshot(repository: str, revision: str | None, *, local_files_only: bool) -> tuple[Path, str | None]:
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repository, revision=revision, local_files_only=local_files_only))
    resolved_rev = revision or path.name
    return path, resolved_rev


def run_vibevoice(audio: Path, *, local_files_only: bool) -> dict:
    import mlx.core as mx
    from mlx_audio.stt.utils import load_model

    repository, revision = MODELS["vibevoice"]
    started = perf_counter()
    model_path, resolved_rev = local_snapshot(repository, revision, local_files_only=local_files_only)
    model = load_model(str(model_path), strict=True)
    setup_seconds = perf_counter() - started

    started = perf_counter()
    result = model.generate(str(audio), temperature=0.0)
    inference_seconds = perf_counter() - started

    segments = []
    non_speech_events = []
    unassigned_speech_segments = 0

    for s in result.segments:
        if s.get("start") is None or s.get("end") is None:
            continue
        start = float(s["start"])
        end = float(s["end"])
        text = str(s.get("text", ""))
        if end <= start or not text.strip():
            continue
        speaker = str(s["speaker_id"]) if s.get("speaker_id") is not None else None
        item = {
            "start": start,
            "end": end,
            "speaker": speaker,
            "text": text,
        }
        if speaker is None and is_non_speech_event(text):
            non_speech_events.append(item)
        else:
            if speaker is None:
                unassigned_speech_segments += 1
            segments.append(item)

    if not segments:
        raise ValueError("VibeVoice produced no structured speaker turns")

    speakers = sorted({s["speaker"] for s in segments if s["speaker"] is not None})
    return {
        "models": {repository: resolved_rev},
        "setup_seconds": setup_seconds,
        "processing_seconds": inference_seconds,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "speaker_count": len(speakers),
        "speakers": speakers,
        "unassigned_speech_segments": unassigned_speech_segments,
        "non_speech_events": non_speech_events,
        "segments_without_timestamps": len(result.segments) - len(segments) - len(non_speech_events),
        "raw_output": result.text,
        "segments": segments,
    }


def _run_cohere_pipeline(
    audio: Path,
    *,
    backend: str,
    transcript_mode: str,
    local_files_only: bool,
    diarizer_setup_fn,
    diarizer_run_fn,
) -> dict:
    import mlx.core as mx
    from mlx_audio.stt.utils import load_model

    apply_cohere_alignment_patch()
    repository, revision = MODELS[backend]

    t0 = perf_counter()
    model_path, resolved_rev = local_snapshot(repository, revision, local_files_only=local_files_only)
    model = load_model(str(model_path), strict=True)
    asr_setup_seconds = perf_counter() - t0

    t0 = perf_counter()
    diarizer_state = diarizer_setup_fn()
    diarizer_setup_seconds = perf_counter() - t0
    setup_seconds = asr_setup_seconds + diarizer_setup_seconds

    t0 = perf_counter()
    reset_alignment_fallbacks()
    asr = model.generate(
        str(audio),
        language="zh",
        transcript_mode=transcript_mode,
        word_timestamps=True,
    )
    asr_seconds = perf_counter() - t0
    alignment_fallbacks = get_alignment_fallbacks()

    t0 = perf_counter()
    selected_turns, diar_meta, diar_models = diarizer_run_fn(diarizer_state)
    diarization_seconds = perf_counter() - t0

    t0 = perf_counter()
    words = [word for segment in asr.segments for word in segment.get("words", [])]
    aligned = align_words_to_turns(words, selected_turns)
    alignment_seconds = perf_counter() - t0

    if not aligned["words"] or not selected_turns:
        raise ValueError("Cohere or diarizer produced no timed output")

    aligned_text = "".join(w["text"] for w in aligned["words"])
    asr_chars = count_non_punct_chars(asr.text)
    aligned_chars = count_non_punct_chars(aligned_text)
    char_retention_ratio = round(aligned_chars / asr_chars, 6) if asr_chars > 0 else 1.0

    speakers = sorted({t["speaker"] for t in aligned["turns"] if t["speaker"] is not None})
    result = {
        "models": {repository: resolved_rev, **diar_models},
        "transcript_mode": transcript_mode,
        "asr_setup_seconds": asr_setup_seconds,
        "diarizer_setup_seconds": diarizer_setup_seconds,
        "setup_seconds": setup_seconds,
        "processing_seconds": asr_seconds + diarization_seconds + alignment_seconds,
        "asr_seconds": asr_seconds,
        "diarization_seconds": diarization_seconds,
        "alignment_seconds": alignment_seconds,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "asr_non_punct_chars": asr_chars,
        "aligned_non_punct_chars": aligned_chars,
        "char_retention_ratio": char_retention_ratio,
        "alignment_fallback_count": len(alignment_fallbacks),
        "alignment_fallback_chunks": alignment_fallbacks,
        "speaker_count": len(speakers),
        "speakers": speakers,
        "unassigned_words": aligned["unassigned_words"],
        "text": asr.text,
        "turns": aligned["turns"],
        "segments": aligned["words"],
    }
    result.update(diar_meta)
    return result


def _run_cohere_senko_core(
    audio: Path,
    *,
    backend: str,
    transcript_mode: str,
    senko_segments: str,
    senko_mer_cos: float | None,
    local_files_only: bool,
    free_asr_model: bool = False,
) -> tuple[dict, object, list[dict], dict]:
    import mlx.core as mx
    from mlx_audio.stt.utils import load_model
    from senko import Diarizer

    apply_cohere_alignment_patch()
    repository, revision = MODELS[backend]

    t0 = perf_counter()
    model_path, resolved_rev = local_snapshot(repository, revision, local_files_only=local_files_only)
    model = load_model(str(model_path), strict=True)
    asr_setup_seconds = perf_counter() - t0

    t0 = perf_counter()
    diarizer = Diarizer(device="coreml", warmup=False, mer_cos=senko_mer_cos)
    diarizer_setup_seconds = perf_counter() - t0
    setup_seconds = asr_setup_seconds + diarizer_setup_seconds

    t0 = perf_counter()
    reset_alignment_fallbacks()
    asr = model.generate(
        str(audio),
        language="zh",
        transcript_mode=transcript_mode,
        word_timestamps=True,
    )
    asr_seconds = perf_counter() - t0
    alignment_fallbacks = get_alignment_fallbacks()

    if free_asr_model:
        del model
        mx.clear_cache()

    t0 = perf_counter()
    diar_out = diarizer.diarize(wav_path=str(audio))
    diarization_seconds = perf_counter() - t0
    if diar_out is None:
        raise ValueError("Senko detected no speech in audio")

    raw_turns = diar_out["raw_segments"]
    merged_turns = diar_out["merged_segments"]
    selected_turns = merged_turns if senko_segments == "merged" else raw_turns
    global_centroids = diar_out.get("speaker_centroids") or {}

    t0 = perf_counter()
    words = [word for segment in asr.segments for word in segment.get("words", [])]
    aligned = align_words_to_turns(words, selected_turns)
    alignment_seconds = perf_counter() - t0

    if not aligned["words"] or not selected_turns:
        raise ValueError("Cohere or Senko produced no timed output")

    aligned_text = "".join(w["text"] for w in aligned["words"])
    asr_chars = count_non_punct_chars(asr.text)
    aligned_chars = count_non_punct_chars(aligned_text)
    char_retention_ratio = round(aligned_chars / asr_chars, 6) if asr_chars > 0 else 1.0

    speakers = sorted({t["speaker"] for t in aligned["turns"] if t["speaker"] is not None})
    base_result = {
        "models": {repository: resolved_rev, "senko": version("senko")},
        "transcript_mode": transcript_mode,
        "senko_segments_mode": senko_segments,
        "senko_mer_cos": senko_mer_cos,
        "asr_setup_seconds": asr_setup_seconds,
        "diarizer_setup_seconds": diarizer_setup_seconds,
        "setup_seconds": setup_seconds,
        "processing_seconds": asr_seconds + diarization_seconds + alignment_seconds,
        "asr_seconds": asr_seconds,
        "diarization_seconds": diarization_seconds,
        "alignment_seconds": alignment_seconds,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "asr_non_punct_chars": asr_chars,
        "aligned_non_punct_chars": aligned_chars,
        "char_retention_ratio": char_retention_ratio,
        "alignment_fallback_count": len(alignment_fallbacks),
        "alignment_fallback_chunks": alignment_fallbacks,
        "speaker_count": len(speakers),
        "speakers": speakers,
        "unassigned_words": aligned["unassigned_words"],
        "raw_speakers_detected": diar_out.get("raw_speakers_detected"),
        "merged_speakers_detected": diar_out.get("merged_speakers_detected"),
        "centroid_cosine_similarity": compute_centroid_similarity(global_centroids),
        "senko_timing_stats": diar_out.get("timing_stats"),
        "text": asr.text,
        "diarization_raw": raw_turns,
        "diarization_merged": merged_turns,
        "turns": aligned["turns"],
        "segments": aligned["words"],
    }
    return base_result, diarizer, selected_turns, global_centroids


def run_cohere_senko(
    audio: Path,
    *,
    backend: str,
    transcript_mode: str,
    senko_segments: str,
    senko_mer_cos: float | None,
    local_files_only: bool,
) -> dict:
    result, _, _, _ = _run_cohere_senko_core(
        audio,
        backend=backend,
        transcript_mode=transcript_mode,
        senko_segments=senko_segments,
        senko_mer_cos=senko_mer_cos,
        local_files_only=local_files_only,
        free_asr_model=False,
    )
    return result


def run_cohere_pyannote(
    audio: Path,
    *,
    backend: str,
    transcript_mode: str,
    pyannote_mode: str,
    pyannote_device: str,
    local_files_only: bool,
) -> dict:
    def _setup():
        return load_pyannote_pipeline(PYANNOTE_COMMUNITY_REPO, device=pyannote_device)

    def _run(state):
        pipeline, device_used = state
        diar_out = run_pyannote_diarization(
            pipeline,
            audio,
            device_used=device_used,
            allow_cpu_fallback=(pyannote_device == "auto"),
        )
        selected_turns = (
            diar_out["exclusive_turns"] if pyannote_mode == "exclusive" else diar_out["standard_turns"]
        )
        meta = {
            "pyannote_mode": pyannote_mode,
            "pyannote_device_requested": pyannote_device,
            "pyannote_device_used": diar_out["device_used"],
            "exclusive_speakers_detected": diar_out["exclusive_speakers_detected"],
            "standard_speakers_detected": diar_out["standard_speakers_detected"],
            "diarization_exclusive": diar_out["exclusive_turns"],
            "diarization_standard": diar_out["standard_turns"],
        }
        return selected_turns, meta, {PYANNOTE_COMMUNITY_REPO: f"pyannote-audio=={version('pyannote-audio')}"}

    return _run_cohere_pipeline(
        audio,
        backend=backend,
        transcript_mode=transcript_mode,
        local_files_only=local_files_only,
        diarizer_setup_fn=_setup,
        diarizer_run_fn=_run,
    )


def run_hybrid_cohere_vibevoice(
    audio: Path,
    *,
    audio_duration: float,
    transcript_mode: str,
    senko_segments: str,
    senko_mer_cos: float | None,
    pyannote_device: str,
    overlap_min_sec: float,
    fallback_pad_sec: float,
    fallback_merge_gap: float,
    min_window_overlap_sec: float,
    max_window_seconds: float,
    max_fallback_ratio: float,
    local_files_only: bool,
) -> dict:
    import mlx.core as mx
    from mlx_audio.stt.utils import load_model

    cohere_repo, _ = MODELS["cohere-2b-senko"]
    vv_repo, vv_rev = MODELS["vibevoice"]
    effective_mer_cos = DEFAULT_HYBRID_MER_COS if senko_mer_cos is None else senko_mer_cos

    fast_res, diarizer, selected_turns, global_centroids = _run_cohere_senko_core(
        audio,
        backend="cohere-2b-senko",
        transcript_mode=transcript_mode,
        senko_segments=senko_segments,
        senko_mer_cos=effective_mer_cos,
        local_files_only=local_files_only,
        free_asr_model=True,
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
    char_retention_ratio = fast_res["char_retention_ratio"]

    # 3. Lightweight pyannote segmentation-only overlap detection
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

    # 4. Slow Path: VibeVoice 4-bit on fallback windows + CAM++ mapping
    vibevoice_setup_seconds = 0.0
    fallback_vibevoice_seconds = 0.0
    fallback_mapping_seconds = 0.0
    fallback_windows_data: list[dict] = []

    if fallback_windows:
        t0 = perf_counter()
        vv_path, resolved_vv_rev = local_snapshot(vv_repo, vv_rev, local_files_only=local_files_only)
        vv_model = load_model(str(vv_path), strict=True)
        vibevoice_setup_seconds = perf_counter() - t0

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for idx, win in enumerate(fallback_windows):
                clip_path = tmp_root / f"fallback_{idx:03d}.wav"
                actual_clip_dur = slice_wav_segment(audio, clip_path, win["start"], win["end"])

                clip_max_tokens = compute_vibevoice_max_tokens(actual_clip_dur)
                t_vv = perf_counter()
                vv_res = vv_model.generate(str(clip_path), temperature=0.0, max_tokens=clip_max_tokens)
                vv_elapsed = perf_counter() - t_vv
                fallback_vibevoice_seconds += vv_elapsed

                t_map = perf_counter()
                clip_local_turns = []
                global_local_turns = []
                for s in vv_res.segments:
                    if s.get("start") is None or s.get("end") is None:
                        continue
                    txt = str(s.get("text", ""))
                    spk = str(s["speaker_id"]) if s.get("speaker_id") is not None else None
                    if spk is None and is_non_speech_event(txt):
                        continue
                    cs = max(0.0, min(actual_clip_dur, float(s["start"])))
                    ce = max(0.0, min(actual_clip_dur, float(s["end"])))
                    if ce <= cs or not txt.strip():
                        continue
                    clip_local_turns.append({"start": cs, "end": ce, "speaker": spk, "text": txt})
                    global_local_turns.append(
                        {
                            "start": round(win["start"] + cs, 3),
                            "end": round(win["start"] + ce, 3),
                            "speaker": spk,
                            "text": txt,
                        }
                    )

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

    setup_seconds = asr_setup_seconds + diarizer_setup_seconds + overlap_setup_seconds + vibevoice_setup_seconds
    processing_seconds = (
        asr_seconds
        + diarization_seconds
        + alignment_seconds
        + overlap_detection_seconds
        + fallback_vibevoice_seconds
        + fallback_mapping_seconds
        + splice_seconds
    )

    speakers = sorted({t["speaker"] for t in hybrid_turns if t.get("speaker") is not None})
    return {
        "models": {
            cohere_repo: resolved_cohere_rev,
            "senko": version("senko"),
            f"{PYANNOTE_COMMUNITY_REPO}/segmentation": f"pyannote-audio=={version('pyannote-audio')}",
            vv_repo: resolved_vv_rev,
        },
        "transcript_mode": transcript_mode,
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
        "peak_mlx_bytes": mx.get_peak_memory(),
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


def main() -> None:
    load_dotenv()
    if not os.environ.get("HF_HOME"):
        os.environ["HF_HOME"] = default_hf_home()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=tuple(MODELS.keys()))
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offset", type=float, default=0.0, help="Start time in the original recording")
    parser.add_argument("--transcript-mode", choices=("verbatim", "clean"), default="verbatim")
    parser.add_argument("--senko-segments", choices=("merged", "raw"), default="merged")
    parser.add_argument("--senko-mer-cos", type=float, default=None)
    parser.add_argument("--pyannote-mode", choices=("exclusive", "standard"), default="exclusive")
    parser.add_argument("--pyannote-device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--overlap-min-sec", type=float, default=DEFAULT_OVERLAP_MIN_SEC)
    parser.add_argument("--fallback-pad-sec", type=float, default=DEFAULT_FALLBACK_PAD_SEC)
    parser.add_argument("--fallback-merge-gap", type=float, default=DEFAULT_FALLBACK_MERGE_GAP)
    parser.add_argument("--min-window-overlap-sec", type=float, default=DEFAULT_MIN_WINDOW_OVERLAP_SEC)
    parser.add_argument("--max-window-seconds", type=float, default=DEFAULT_MAX_WINDOW_SECONDS)
    parser.add_argument("--max-fallback-ratio", type=float, default=DEFAULT_MAX_FALLBACK_RATIO)
    parser.add_argument(
        "--allow-online",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow Hugging Face network access (use --no-allow-online to force offline)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output JSON if it exists")
    args = parser.parse_args()

    if not args.overwrite and args.output.exists():
        parser.error(f"Output path already exists (pass --overwrite to replace): {args.output}")

    if args.allow_online:
        os.environ.pop("HF_HUB_OFFLINE", None)
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"

    with wave.open(str(args.audio), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            parser.error("Input must be a 16 kHz mono 16-bit PCM WAV")
        duration = audio.getnframes() / audio.getframerate()

    if duration <= 0:
        parser.error("Input WAV has no audio frames")
    if args.backend == "vibevoice" and duration > 59 * 60:
        parser.error("This MLX VibeVoice implementation truncates audio beyond 59 minutes")

    local_files_only = not args.allow_online
    if args.backend == "vibevoice":
        result = run_vibevoice(args.audio, local_files_only=local_files_only)
    elif args.backend == "cohere-2b-pyannote":
        result = run_cohere_pyannote(
            args.audio,
            backend=args.backend,
            transcript_mode=args.transcript_mode,
            pyannote_mode=args.pyannote_mode,
            pyannote_device=args.pyannote_device,
            local_files_only=local_files_only,
        )
    elif args.backend == "hybrid-cohere-vibevoice":
        result = run_hybrid_cohere_vibevoice(
            args.audio,
            audio_duration=duration,
            transcript_mode=args.transcript_mode,
            senko_segments=args.senko_segments,
            senko_mer_cos=args.senko_mer_cos,
            pyannote_device=args.pyannote_device,
            overlap_min_sec=args.overlap_min_sec,
            fallback_pad_sec=args.fallback_pad_sec,
            fallback_merge_gap=args.fallback_merge_gap,
            min_window_overlap_sec=args.min_window_overlap_sec,
            max_window_seconds=args.max_window_seconds,
            max_fallback_ratio=args.max_fallback_ratio,
            local_files_only=local_files_only,
        )
    else:
        result = run_cohere_senko(
            args.audio,
            backend=args.backend,
            transcript_mode=args.transcript_mode,
            senko_segments=args.senko_segments,
            senko_mer_cos=args.senko_mer_cos,
            local_files_only=local_files_only,
        )

    result.update(
        backend=args.backend,
        audio=args.audio.name,
        source_offset_seconds=args.offset,
        audio_seconds=duration,
        rtf=result["processing_seconds"] / duration,
        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        mlx_audio_version=version("mlx-audio"),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    with args.output.open(mode, encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
