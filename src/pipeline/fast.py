"""Fast-path ASR + Diarization pipelines shared across MLX (M4) and CUDA/vLLM."""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from src.alignment.aligner import align_words_to_turns
from src.asr.cohere_guard import GuardThresholds
from src.asr.cohere_mlx import (
    COHERE_MLX_MODELS,
    clear_mlx_cache,
    load_cohere_mlx_model,
    transcribe_cohere_mlx,
)
from src.asr.cohere_patch import count_non_punct_chars
from src.asr.cohere_vllm import (
    COHERE_CUDA_MODELS,
    load_cohere_transformers_cuda,
    transformers_revision,
    transcribe_cohere_transformers_cuda,
    transcribe_cohere_vllm_http,
)
from src.asr.vibevoice_mlx import (
    VIBEVOICE_MLX_MODEL,
    load_vibevoice_mlx_model,
    transcribe_vibevoice_mlx,
)
from src.diarization.pyannote_runner import (
    PYANNOTE_COMMUNITY_REPO,
    load_pyannote_pipeline,
    run_pyannote_diarization,
)
from src.diarization.senko_runner import load_senko_diarizer, run_senko_diarization

MODELS: dict[str, tuple[str, str | None]] = {
    "vibevoice": VIBEVOICE_MLX_MODEL,
    "cohere-nano-senko": COHERE_MLX_MODELS["cohere-nano"],
    "cohere-2b-senko": COHERE_MLX_MODELS["cohere-2b"],
    "cohere-2b-pyannote": COHERE_MLX_MODELS["cohere-2b"],
    "hybrid-cohere-vibevoice": COHERE_MLX_MODELS["cohere-2b"],
    "cohere-2b-vllm-senko": (COHERE_CUDA_MODELS["cohere-2b-vllm"], None),
    "cohere-2b-cuda-senko": (COHERE_CUDA_MODELS["cohere-2b"], None),
    "cohere-nano-cuda-senko": (COHERE_CUDA_MODELS["cohere-nano"], None),
}


def get_peak_mlx_bytes() -> int:
    """Return MLX peak memory in bytes if mlx.core was imported, else 0."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return 0
    return int(mx.get_peak_memory())


def safe_package_version(dist_name: str) -> str | None:
    """Return installed distribution version or None if absent on the current platform."""
    try:
        return version(dist_name)
    except PackageNotFoundError:
        return None


def _build_aligned_result(
    *,
    models: dict[str, Any],
    transcript_mode: str,
    asr_setup_seconds: float,
    diarizer_setup_seconds: float,
    asr_out: dict[str, Any],
    diarization_seconds: float,
    selected_turns: list[dict[str, Any]],
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    """Align ASR words to diarization turns and build the standard benchmark result payload."""
    t_align = perf_counter()
    words = asr_out["words"]
    aligned = align_words_to_turns(words, selected_turns)
    alignment_seconds = perf_counter() - t_align

    if not aligned["words"] or not selected_turns:
        raise ValueError("ASR or diarizer produced no timed output")

    aligned_text = "".join(w["text"] for w in aligned["words"])
    asr_chars = asr_out["asr_non_punct_chars"]
    aligned_chars = count_non_punct_chars(aligned_text)
    char_retention_ratio = round(aligned_chars / asr_chars, 6) if asr_chars > 0 else 1.0
    asr_seconds = float(asr_out["asr_seconds"])
    alignment_fallbacks = asr_out.get("alignment_fallbacks", [])

    speakers = sorted({t["speaker"] for t in aligned["turns"] if t["speaker"] is not None})
    result = {
        "models": models,
        "transcript_mode": transcript_mode,
        "asr_setup_seconds": asr_setup_seconds,
        "diarizer_setup_seconds": diarizer_setup_seconds,
        "setup_seconds": asr_setup_seconds + diarizer_setup_seconds,
        "processing_seconds": asr_seconds + diarization_seconds + alignment_seconds,
        "asr_seconds": asr_seconds,
        "diarization_seconds": diarization_seconds,
        "alignment_seconds": alignment_seconds,
        "peak_mlx_bytes": get_peak_mlx_bytes(),
        "asr_non_punct_chars": asr_chars,
        "aligned_non_punct_chars": aligned_chars,
        "char_retention_ratio": char_retention_ratio,
        "alignment_fallback_count": len(alignment_fallbacks),
        "alignment_fallback_chunks": alignment_fallbacks,
        "speaker_count": len(speakers),
        "speakers": speakers,
        "unassigned_words": aligned["unassigned_words"],
        "text": asr_out["text"],
        "turns": aligned["turns"],
        "segments": aligned["words"],
    }
    result.update(extra_meta)
    if asr_out.get("cohere_guard"):
        # Only present when the Cohere repetition guard ran; absent output stays baseline-compatible.
        result["cohere_guard"] = asr_out["cohere_guard"]
    return result


def run_vibevoice(audio: Path, *, local_files_only: bool) -> dict[str, Any]:
    """Run single-model MLX VibeVoice-ASR 4-bit benchmark."""
    repository, revision = MODELS["vibevoice"]
    model, resolved_rev, setup_seconds = load_vibevoice_mlx_model(
        repository,
        revision,
        local_files_only=local_files_only,
    )
    vv_out = transcribe_vibevoice_mlx(model, audio)
    segments = vv_out["segments"]
    if not segments:
        raise ValueError("VibeVoice produced no structured speaker turns")

    speakers = sorted({s["speaker"] for s in segments if s["speaker"] is not None})
    return {
        "models": {repository: resolved_rev},
        "setup_seconds": setup_seconds,
        "processing_seconds": vv_out["inference_seconds"],
        "peak_mlx_bytes": get_peak_mlx_bytes(),
        "speaker_count": len(speakers),
        "speakers": speakers,
        "unassigned_speech_segments": vv_out["unassigned_speech_segments"],
        "non_speech_events": vv_out["non_speech_events"],
        "segments_without_timestamps": vv_out["segments_without_timestamps"],
        "raw_output": vv_out["raw_output"],
        "segments": segments,
    }


def _run_cohere_senko_shared(
    audio: Path,
    *,
    asr_model_label: str,
    asr_resolved_rev: str | None,
    asr_setup_seconds: float,
    asr_run_fn: Callable[[], dict[str, Any]],
    transcript_mode: str,
    senko_segments: str,
    senko_mer_cos: float | None,
    senko_device: str,
) -> tuple[dict[str, Any], Any, list[dict[str, Any]], dict[str, Any]]:
    """Shared Cohere + Senko orchestration helper for MLX, Transformers CUDA, and vLLM HTTP."""
    diarizer, device_used, diarizer_setup_seconds = load_senko_diarizer(
        device=senko_device,
        warmup=False,
        mer_cos=senko_mer_cos,
    )
    asr_out = asr_run_fn()
    diar_res = run_senko_diarization(diarizer, audio, segments_mode=senko_segments)
    selected_turns = diar_res["selected_turns"]

    extra_meta = {
        "senko_device_used": device_used,
        "senko_segments_mode": senko_segments,
        "senko_mer_cos": senko_mer_cos,
        "raw_speakers_detected": diar_res["raw_speakers_detected"],
        "merged_speakers_detected": diar_res["merged_speakers_detected"],
        "centroid_cosine_similarity": diar_res["centroid_cosine_similarity"],
        "senko_timing_stats": diar_res["timing_stats"],
        "diarization_raw": diar_res["raw_turns"],
        "diarization_merged": diar_res["merged_turns"],
    }
    base_result = _build_aligned_result(
        models={asr_model_label: asr_resolved_rev, "senko": diar_res["senko_version"]},
        transcript_mode=transcript_mode,
        asr_setup_seconds=asr_setup_seconds,
        diarizer_setup_seconds=diarizer_setup_seconds,
        asr_out=asr_out,
        diarization_seconds=diar_res["diarization_seconds"],
        selected_turns=selected_turns,
        extra_meta=extra_meta,
    )
    return base_result, diarizer, selected_turns, diar_res["global_centroids"]


def run_cohere_senko_core(
    audio: Path,
    *,
    backend: str,
    transcript_mode: str,
    senko_segments: str,
    senko_mer_cos: float | None,
    local_files_only: bool,
    senko_device: str = "auto",
    free_asr_model: bool = False,
    cohere_guard: GuardThresholds | None = None,
) -> tuple[dict[str, Any], Any, list[dict[str, Any]], dict[str, Any]]:
    """Run MLX Cohere + Senko and optionally free MLX ASR weights before VibeVoice."""
    repository, revision = MODELS[backend]
    model, resolved_rev, asr_setup_seconds = load_cohere_mlx_model(
        repository,
        revision,
        local_files_only=local_files_only,
    )

    def _run_asr() -> dict[str, Any]:
        nonlocal model
        asr_out = transcribe_cohere_mlx(
            model,
            audio,
            transcript_mode=transcript_mode,
            language="zh",
            cohere_guard=cohere_guard,
        )
        if free_asr_model:
            del model
            clear_mlx_cache()
        return asr_out

    return _run_cohere_senko_shared(
        audio,
        asr_model_label=repository,
        asr_resolved_rev=resolved_rev,
        asr_setup_seconds=asr_setup_seconds,
        asr_run_fn=_run_asr,
        transcript_mode=transcript_mode,
        senko_segments=senko_segments,
        senko_mer_cos=senko_mer_cos,
        senko_device=senko_device,
    )


def run_cohere_senko(
    audio: Path,
    *,
    backend: str,
    transcript_mode: str,
    senko_segments: str,
    senko_mer_cos: float | None,
    local_files_only: bool,
    senko_device: str = "auto",
    cohere_guard: GuardThresholds | None = None,
) -> dict[str, Any]:
    """Run Fast Path MLX Cohere + Senko benchmark."""
    result, _, _, _ = run_cohere_senko_core(
        audio,
        backend=backend,
        transcript_mode=transcript_mode,
        senko_segments=senko_segments,
        senko_mer_cos=senko_mer_cos,
        local_files_only=local_files_only,
        senko_device=senko_device,
        free_asr_model=False,
        cohere_guard=cohere_guard,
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
    cohere_guard: GuardThresholds | None = None,
) -> dict[str, Any]:
    """Run MLX Cohere + pyannote community-1 benchmark."""
    repository, revision = MODELS[backend]
    model, resolved_rev, asr_setup_seconds = load_cohere_mlx_model(
        repository,
        revision,
        local_files_only=local_files_only,
    )
    t_diar_setup = perf_counter()
    pipeline, device_used = load_pyannote_pipeline(PYANNOTE_COMMUNITY_REPO, device=pyannote_device)
    diarizer_setup_seconds = perf_counter() - t_diar_setup

    asr_out = transcribe_cohere_mlx(
        model,
        audio,
        transcript_mode=transcript_mode,
        language="zh",
        cohere_guard=cohere_guard,
    )

    t_diar = perf_counter()
    diar_out = run_pyannote_diarization(
        pipeline,
        audio,
        device_used=device_used,
        allow_cpu_fallback=(pyannote_device == "auto"),
    )
    diarization_seconds = perf_counter() - t_diar

    selected_turns = (
        diar_out["exclusive_turns"] if pyannote_mode == "exclusive" else diar_out["standard_turns"]
    )
    pyannote_ver = safe_package_version("pyannote-audio")
    extra_meta = {
        "pyannote_mode": pyannote_mode,
        "pyannote_device_requested": pyannote_device,
        "pyannote_device_used": diar_out["device_used"],
        "exclusive_speakers_detected": diar_out["exclusive_speakers_detected"],
        "standard_speakers_detected": diar_out["standard_speakers_detected"],
        "diarization_exclusive": diar_out["exclusive_turns"],
        "diarization_standard": diar_out["standard_turns"],
    }
    return _build_aligned_result(
        models={repository: resolved_rev, PYANNOTE_COMMUNITY_REPO: f"pyannote-audio=={pyannote_ver}"},
        transcript_mode=transcript_mode,
        asr_setup_seconds=asr_setup_seconds,
        diarizer_setup_seconds=diarizer_setup_seconds,
        asr_out=asr_out,
        diarization_seconds=diarization_seconds,
        selected_turns=selected_turns,
        extra_meta=extra_meta,
    )


def run_cohere_vllm_senko(
    audio: Path,
    *,
    vllm_url: str = "http://127.0.0.1:8000",
    vllm_model: str = "cohere",
    senko_segments: str = "merged",
    senko_mer_cos: float | None = 0.81,
    senko_device: str = "auto",
) -> dict[str, Any]:
    """Run Cohere 2B via OpenAI-compatible vLLM endpoint + Senko diarization."""
    repository, _ = MODELS["cohere-2b-vllm-senko"]
    base_result, _, _, _ = _run_cohere_senko_shared(
        audio,
        asr_model_label=repository,
        asr_resolved_rev=None,
        asr_setup_seconds=0.0,
        asr_run_fn=lambda: transcribe_cohere_vllm_http(
            audio,
            base_url=vllm_url,
            model=vllm_model,
            language="zh",
        ),
        transcript_mode="vllm",
        senko_segments=senko_segments,
        senko_mer_cos=senko_mer_cos,
        senko_device=senko_device,
    )
    return base_result


def run_cohere_cuda_senko(
    audio: Path,
    *,
    backend: str = "cohere-2b-cuda-senko",
    transcript_mode: str = "clean",
    senko_segments: str = "merged",
    senko_mer_cos: float | None = 0.81,
    senko_device: str = "auto",
    local_files_only: bool = False,
    cohere_guard: GuardThresholds | None = None,
) -> dict[str, Any]:
    """Run Cohere Transcribe 2 (2B / Nano) via Hugging Face Transformers CUDA + Senko."""
    repository, _ = MODELS[backend]
    processor, model, asr_setup_seconds = load_cohere_transformers_cuda(
        repository,
        local_files_only=local_files_only,
    )

    def _run_asr() -> dict[str, Any]:
        if cohere_guard is None:
            return transcribe_cohere_transformers_cuda(
                processor,
                model,
                audio,
                transcript_mode=transcript_mode,
                language="zh",
            )
        return transcribe_cohere_transformers_cuda(
            processor,
            model,
            audio,
            transcript_mode=transcript_mode,
            language="zh",
            cohere_guard=cohere_guard,
        )

    base_result, _, _, _ = _run_cohere_senko_shared(
        audio,
        asr_model_label=repository,
        asr_resolved_rev=transformers_revision(model),
        asr_setup_seconds=asr_setup_seconds,
        asr_run_fn=_run_asr,
        transcript_mode=transcript_mode,
        senko_segments=senko_segments,
        senko_mer_cos=senko_mer_cos,
        senko_device=senko_device,
    )
    return base_result
