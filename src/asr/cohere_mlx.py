"""MLX Cohere Transcribe 2 (2B / Nano) ASR backend for Apple Silicon."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from src.asr.cohere_patch import (
    apply_cohere_alignment_patch,
    count_non_punct_chars,
    get_alignment_fallbacks,
    reset_alignment_fallbacks,
)

COHERE_MLX_MODELS: dict[str, tuple[str, str | None]] = {
    "cohere-nano": (
        "mlx-community/cohere-transcribe-2.0-nano-6bit",
        "bcfe9cf6e6e81ee292267957db51aca8709ed5f6",
    ),
    "cohere-2b": (
        "mlx-community/cohere-transcribe-2.0-6bit",
        "5084d9c8cb806833dbd92568fb333dfb12a4c49a",
    ),
}


def local_snapshot(
    repository: str,
    revision: str | None,
    *,
    local_files_only: bool,
) -> tuple[Path, str | None]:
    """Resolve a Hugging Face model snapshot path cleanly offline or online."""
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repository, revision=revision, local_files_only=local_files_only))
    resolved_rev = revision or path.name
    return path, resolved_rev


def load_cohere_mlx_model(
    repository: str,
    revision: str | None,
    *,
    local_files_only: bool,
) -> tuple[Any, str | None, float]:
    """Apply CJK alignment patches and load an MLX Cohere Transcribe model."""
    from mlx_audio.stt.utils import load_model

    apply_cohere_alignment_patch()
    started = perf_counter()
    model_path, resolved_rev = local_snapshot(repository, revision, local_files_only=local_files_only)
    model = load_model(str(model_path), strict=True)
    return model, resolved_rev, perf_counter() - started


def clear_mlx_cache() -> None:
    """Release cached MLX allocations if mlx.core is loaded."""
    import mlx.core as mx

    mx.clear_cache()


def transcribe_cohere_mlx(
    model: Any,
    audio: Path,
    *,
    transcript_mode: str = "verbatim",
    language: str = "zh",
) -> dict[str, Any]:
    """Run MLX Cohere inference and return normalized text and word timestamps."""
    started = perf_counter()
    reset_alignment_fallbacks()
    asr = model.generate(
        str(audio),
        language=language,
        transcript_mode=transcript_mode,
        word_timestamps=True,
    )
    asr_seconds = perf_counter() - started
    alignment_fallbacks = get_alignment_fallbacks()
    words = [word for segment in asr.segments for word in segment.get("words", [])]
    return {
        "text": asr.text,
        "words": words,
        "asr_seconds": asr_seconds,
        "alignment_fallbacks": alignment_fallbacks,
        "asr_non_punct_chars": count_non_punct_chars(asr.text),
    }
