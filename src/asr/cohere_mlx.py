"""MLX Cohere Transcribe 2 (2B / Nano) ASR backend for Apple Silicon."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from src.asr.cohere_guard import (
    ChunkTelemetry,
    DecodeObserver,
    GuardOutcome,
    GuardThresholds,
    SegmentRun,
    guard_cohere_output,
)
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
    cohere_guard: GuardThresholds | None = None,
) -> dict[str, Any]:
    """Run MLX Cohere inference and return normalized text and word timestamps.

    With ``cohere_guard`` set, decode telemetry is observed per chunk and suspicious chunks are
    re-run in halves (see ``src.asr.cohere_guard``). The whole cost of the guard is then folded into
    ``asr_seconds`` exactly once: the sub-inferences (``rerun_seconds``) plus the rest of the guard
    stage (``overhead_seconds``: re-reading the audio, scanning chunks, validating and splicing).
    Downstream, ``processing_seconds`` is ASR + diarization + alignment seconds and ``rtf`` divides it
    by the audio seconds, so both carry the guard cost once. With the guard left unset nothing extra
    is measured or reported.
    """
    started = perf_counter()
    reset_alignment_fallbacks()
    if cohere_guard is None:
        thresholds = None
        asr = model.generate(
            str(audio),
            language=language,
            transcript_mode=transcript_mode,
            word_timestamps=True,
        )
        telemetry = None
    else:
        thresholds = cohere_guard.validated()
        with DecodeObserver(model) as observer:
            asr = model.generate(
                str(audio),
                language=language,
                transcript_mode=transcript_mode,
                word_timestamps=True,
            )
        telemetry = observer.telemetry(len(asr.segments))
    asr_seconds = perf_counter() - started
    text: str = asr.text
    segments: list[dict[str, Any]] = asr.segments
    alignment_fallbacks = get_alignment_fallbacks()
    result: dict[str, Any] = {}

    if thresholds is not None:
        outcome = _guard_output(
            model,
            audio,
            asr,
            thresholds=thresholds,
            telemetry=telemetry,
            language=language,
            transcript_mode=transcript_mode,
        )
        text, segments = outcome.text, outcome.segments
        alignment_fallbacks = outcome.alignment_fallbacks
        asr_seconds += outcome.rerun_seconds + outcome.overhead_seconds  # sub-inference + rest, once
        result["cohere_guard"] = outcome.report

    words = [word for segment in segments for word in segment.get("words", [])]
    result.update(
        {
            "text": text,
            "words": words,
            "asr_seconds": asr_seconds,
            "alignment_fallbacks": alignment_fallbacks,
            "asr_non_punct_chars": count_non_punct_chars(text),
        }
    )
    return result


def _load_waveform(audio: Path, sample_rate: int) -> Any:
    """The waveform exactly as ``generate`` reads it: the upstream loader at the model's sample rate."""
    from mlx_audio.stt.utils import load_audio

    return load_audio(str(audio), sr=sample_rate)


def _guard_output(
    model: Any,
    audio: Path,
    asr: Any,
    *,
    thresholds: GuardThresholds,
    telemetry: list[ChunkTelemetry] | None,
    language: str,
    transcript_mode: str,
) -> GuardOutcome:
    """Load the exact waveform ``generate`` consumed and re-run suspicious chunks on its slices.

    The whole stage is timed, so the report separates the sub-inference seconds from everything else
    the guard spends here (re-reading the audio, scanning chunks, validating and splicing).
    """
    guard_started = perf_counter()
    samples = _load_waveform(audio, model.sample_rate)

    def transcribe(segment_samples: Any) -> SegmentRun:
        with DecodeObserver(model) as observer:
            started = perf_counter()
            out = model.generate(
                segment_samples,
                language=language,
                transcript_mode=transcript_mode,
                word_timestamps=True,
            )
            seconds = perf_counter() - started
        return SegmentRun(out, seconds, observer.telemetry(len(out.segments)))

    outcome = guard_cohere_output(
        asr,
        samples=samples,
        sample_rate=model.sample_rate,
        language=language,
        thresholds=thresholds,
        transcribe=transcribe,
        telemetry=telemetry,
    )
    outcome.overhead_seconds = round(max(0.0, perf_counter() - guard_started - outcome.rerun_seconds), 4)
    outcome.report["seconds"]["guard_overhead"] = outcome.overhead_seconds
    outcome.report["seconds"]["guard_total"] = round(outcome.rerun_seconds + outcome.overhead_seconds, 4)
    return outcome
