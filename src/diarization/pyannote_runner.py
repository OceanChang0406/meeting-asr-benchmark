"""Pyannote speaker-diarization-community-1 runner for Apple Silicon / CPU / CUDA."""

from __future__ import annotations

import os
import wave
from pathlib import Path
from typing import Any

import numpy as np

PYANNOTE_COMMUNITY_REPO = "pyannote/speaker-diarization-community-1"


def load_wav_mono_16k(wav_path: Path) -> np.ndarray:
    """Load a 16 kHz mono 16-bit PCM WAV file into float32 samples in [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        if (sr, ch, sw) != (16000, 1, 2):
            raise ValueError(f"Expected 16 kHz mono 16-bit PCM WAV, got {(sr, ch, sw)}")
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def annotation_to_turns(annotation: Any) -> list[dict[str, Any]]:
    """Convert a pyannote Annotation object into sorted turn dicts."""
    turns: list[dict[str, Any]] = []
    for segment, _, speaker in annotation.itertracks(yield_label=True):
        turns.append(
            {
                "start": round(float(segment.start), 4),
                "end": round(float(segment.end), 4),
                "speaker": str(speaker),
            }
        )
    turns.sort(key=lambda item: (item["start"], item["end"]))
    return turns


def resolve_torch_device(device: str = "auto") -> str:
    """Resolve 'auto' to the best available PyTorch device ('cuda', 'mps', or 'cpu')."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_pyannote_pipeline(
    repository: str = PYANNOTE_COMMUNITY_REPO,
    *,
    device: str = "auto",
) -> tuple[Any, str]:
    """Load pyannote Pipeline and move it to the target device with MPS->CPU fallback."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(repository)
    target = resolve_torch_device(device)

    try:
        pipeline.to(torch.device(target))
        device_used = target
    except Exception:
        if device == "auto" and target != "cpu":
            pipeline.to(torch.device("cpu"))
            device_used = "cpu"
        else:
            raise

    return pipeline, device_used


def run_pyannote_diarization(
    pipeline: Any,
    wav_path: Path,
    *,
    device_used: str,
    allow_cpu_fallback: bool = True,
) -> dict[str, Any]:
    """Run pyannote diarization on a WAV file, returning exclusive and standard turns."""
    import torch

    samples = load_wav_mono_16k(wav_path)
    waveform = torch.from_numpy(samples).unsqueeze(0)
    audio_input = {"waveform": waveform, "sample_rate": 16000}

    actual_device = device_used
    try:
        output = pipeline(audio_input)
    except Exception:
        if allow_cpu_fallback and device_used != "cpu":
            pipeline.to(torch.device("cpu"))
            actual_device = "cpu"
            output = pipeline(audio_input)
        else:
            raise

    standard_ann = getattr(output, "speaker_diarization", output)
    exclusive_ann = getattr(output, "exclusive_speaker_diarization", standard_ann)

    standard_turns = annotation_to_turns(standard_ann)
    exclusive_turns = annotation_to_turns(exclusive_ann)
    return {
        "device_used": actual_device,
        "standard_turns": standard_turns,
        "exclusive_turns": exclusive_turns,
        "standard_speakers_detected": len({t["speaker"] for t in standard_turns}),
        "exclusive_speakers_detected": len({t["speaker"] for t in exclusive_turns}),
    }
