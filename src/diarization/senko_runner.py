"""Senko (CAM++) speaker diarization runner for Apple CoreML and NVIDIA CUDA."""

from __future__ import annotations

import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

from src.alignment.aligner import compute_centroid_similarity


def resolve_senko_device(device: str = "auto") -> str:
    """Resolve 'auto' to 'coreml' on Apple Silicon macOS, 'cuda' when CUDA is available, else 'cpu'."""
    if device != "auto":
        return device
    if sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        return "coreml"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def load_senko_diarizer(
    *,
    device: str = "auto",
    warmup: bool = False,
    mer_cos: float | None = None,
) -> tuple[Any, str, float]:
    """Instantiate senko.Diarizer on the resolved backend and return (diarizer, device_used, setup_seconds)."""
    from senko import Diarizer

    target_device = resolve_senko_device(device)
    started = perf_counter()
    diarizer = Diarizer(device=target_device, warmup=warmup, mer_cos=mer_cos)
    return diarizer, target_device, perf_counter() - started


def run_senko_diarization(
    diarizer: Any,
    audio: Path,
    *,
    segments_mode: str = "merged",
) -> dict[str, Any]:
    """Run Senko diarization on a 16 kHz mono WAV and return normalized turns and metadata."""
    started = perf_counter()
    diar_out = diarizer.diarize(wav_path=str(audio))
    diarization_seconds = perf_counter() - started
    if diar_out is None:
        raise ValueError("Senko detected no speech in audio")

    raw_turns = diar_out["raw_segments"]
    merged_turns = diar_out["merged_segments"]
    selected_turns = merged_turns if segments_mode == "merged" else raw_turns
    global_centroids = diar_out.get("speaker_centroids") or {}

    return {
        "diarization_seconds": diarization_seconds,
        "selected_turns": selected_turns,
        "raw_turns": raw_turns,
        "merged_turns": merged_turns,
        "global_centroids": global_centroids,
        "raw_speakers_detected": diar_out.get("raw_speakers_detected"),
        "merged_speakers_detected": diar_out.get("merged_speakers_detected"),
        "centroid_cosine_similarity": compute_centroid_similarity(global_centroids),
        "timing_stats": diar_out.get("timing_stats"),
        "senko_version": version("senko"),
    }
