"""MLX VibeVoice-ASR 4-bit backend for Apple Silicon."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from src.alignment.aligner import is_non_speech_event
from src.asr.cohere_mlx import local_snapshot

VIBEVOICE_MLX_MODEL: tuple[str, str | None] = (
    "mlx-community/VibeVoice-ASR-4bit",
    "a1a15cb6c7b70f76b588af7e12f6fab34d5ab654",
)


def load_vibevoice_mlx_model(
    repository: str = VIBEVOICE_MLX_MODEL[0],
    revision: str | None = VIBEVOICE_MLX_MODEL[1],
    *,
    local_files_only: bool,
) -> tuple[Any, str | None, float]:
    """Load the local MLX VibeVoice-ASR model and return (model, revision, setup_seconds)."""
    from mlx_audio.stt.utils import load_model

    started = perf_counter()
    model_path, resolved_rev = local_snapshot(repository, revision, local_files_only=local_files_only)
    model = load_model(str(model_path), strict=True)
    return model, resolved_rev, perf_counter() - started


def transcribe_vibevoice_mlx(
    model: Any,
    audio: Path,
    *,
    max_tokens: int | None = None,
    clip_duration: float | None = None,
    window_offset: float = 0.0,
) -> dict[str, Any]:
    """Run MLX VibeVoice generation and parse structured speaker/non-speech segments."""
    kwargs: dict[str, Any] = {"temperature": 0.0}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    started = perf_counter()
    result = model.generate(str(audio), **kwargs)
    inference_seconds = perf_counter() - started

    segments: list[dict[str, Any]] = []
    clip_local_turns: list[dict[str, Any]] = []
    non_speech_events: list[dict[str, Any]] = []
    unassigned_speech_segments = 0

    for seg in result.segments:
        if seg.get("start") is None or seg.get("end") is None:
            continue
        raw_start = float(seg["start"])
        raw_end = float(seg["end"])
        if clip_duration is not None:
            raw_start = max(0.0, min(clip_duration, raw_start))
            raw_end = max(0.0, min(clip_duration, raw_end))

        text = str(seg.get("text", ""))
        if raw_end <= raw_start or not text.strip():
            continue

        speaker = str(seg["speaker_id"]) if seg.get("speaker_id") is not None else None
        if speaker is None and is_non_speech_event(text):
            non_speech_events.append(
                {
                    "start": round(window_offset + raw_start, 3) if window_offset else raw_start,
                    "end": round(window_offset + raw_end, 3) if window_offset else raw_end,
                    "speaker": None,
                    "text": text,
                }
            )
            continue

        if speaker is None:
            unassigned_speech_segments += 1

        clip_local_turns.append(
            {"start": raw_start, "end": raw_end, "speaker": speaker, "text": text}
        )
        segments.append(
            {
                "start": round(window_offset + raw_start, 3) if window_offset else raw_start,
                "end": round(window_offset + raw_end, 3) if window_offset else raw_end,
                "speaker": speaker,
                "text": text,
            }
        )

    return {
        "segments": segments,
        "clip_local_turns": clip_local_turns,
        "non_speech_events": non_speech_events,
        "unassigned_speech_segments": unassigned_speech_segments,
        "segments_without_timestamps": len(result.segments) - len(segments) - len(non_speech_events),
        "raw_output": result.text,
        "inference_seconds": inference_seconds,
    }
