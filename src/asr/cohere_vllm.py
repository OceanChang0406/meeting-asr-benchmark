"""CUDA Transformers & OpenAI-compatible vLLM ASR backend for Cohere Transcribe 2."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from src.asr.cohere_patch import count_non_punct_chars

COHERE_CUDA_MODELS: dict[str, str] = {
    "cohere-2b": "CohereLabs/cohere-transcribe-2.0",
    "cohere-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "cohere-2b-vllm": "CohereLabs/cohere-transcribe-2.0-vllm",
}


def parse_openai_verbose_words(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize an OpenAI /v1/audio/transcriptions verbose_json response into word dicts."""
    raw_words = payload.get("words") or []
    normalized: list[dict[str, Any]] = []
    for item in raw_words:
        if item.get("start") is None or item.get("end") is None:
            continue
        text = str(item.get("word") if "word" in item else item.get("text", ""))
        if not text:
            continue
        start = float(item["start"])
        end = max(start, float(item["end"]))
        normalized.append({"text": text, "start": round(start, 4), "end": round(end, 4)})
    return normalized


def transcribe_cohere_vllm_http(
    audio: Path,
    *,
    base_url: str = "http://127.0.0.1:8000",
    model: str = "cohere",
    language: str = "zh",
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Query a running vLLM Cohere ASR server via OpenAI /v1/audio/transcriptions."""
    import requests

    endpoint = f"{base_url.rstrip('/')}/v1/audio/transcriptions"
    started = perf_counter()
    with audio.open("rb") as fh:
        resp = requests.post(
            endpoint,
            files={"file": (audio.name, fh, "audio/wav")},
            data=[
                ("model", model),
                ("language", language),
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "word"),
            ],
            timeout=timeout,
        )
    resp.raise_for_status()
    asr_seconds = perf_counter() - started
    payload = resp.json()

    text = str(payload.get("text", ""))
    words = parse_openai_verbose_words(payload)
    return {
        "text": text,
        "words": words,
        "asr_seconds": asr_seconds,
        "alignment_fallbacks": [],
        "asr_non_punct_chars": count_non_punct_chars(text),
        "raw_response": payload,
    }


def transformers_revision(model: Any) -> str | None:
    """Read the resolved Hugging Face weights commit, if available."""
    rev = getattr(getattr(model, "config", None), "_commit_hash", None)
    return rev.strip() if isinstance(rev, str) and rev.strip() else None


def load_cohere_transformers_cuda(
    model_id: str = COHERE_CUDA_MODELS["cohere-2b"],
    *,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    local_files_only: bool = False,
) -> tuple[Any, Any, float]:
    """Load Cohere Transcribe 2 via Hugging Face Transformers on CUDA."""
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported torch dtype {dtype!r}; expected one of {tuple(dtype_map)}")

    started = perf_counter()
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        device_map=device_map,
        torch_dtype=dtype_map[dtype],
        local_files_only=local_files_only,
    )
    return processor, model, perf_counter() - started


def _extract_transformers_words(raw_timestamps: Any) -> list[dict[str, Any]]:
    """Normalize Transformers align_word_timestamps output into [{text, start, end}]."""
    if isinstance(raw_timestamps, list) and raw_timestamps and isinstance(raw_timestamps[0], list):
        items = raw_timestamps[0]
    elif isinstance(raw_timestamps, list):
        items = raw_timestamps
    else:
        items = []

    words: list[dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        start = entry.get("start")
        end = entry.get("end")
        text = str(entry.get("word") if "word" in entry else entry.get("text", ""))
        if start is None or end is None or not text:
            continue
        words.append(
            {
                "text": text,
                "start": round(float(start), 4),
                "end": round(max(float(start), float(end)), 4),
            }
        )
    return words


def transcribe_cohere_transformers_cuda(
    processor: Any,
    model: Any,
    audio: Path,
    *,
    transcript_mode: str = "clean",
    language: str = "zh",
) -> dict[str, Any]:
    """Run Cohere Transcribe 2 via Transformers on CUDA with 10ms word-level timestamps."""
    import torch

    started = perf_counter()
    inputs = processor.apply_transcription_request(
        str(audio),
        language=language,
        transcript_mode=transcript_mode,
    )
    inputs = inputs.to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        outputs = model.generate(**inputs, return_alignment_logits=True)

    sequences = getattr(outputs, "sequences", outputs)
    decoded = processor.decode(sequences, skip_special_tokens=True)
    text = decoded[0] if isinstance(decoded, list) else str(decoded)
    raw_timestamps = processor.align_word_timestamps(outputs, processor.tokenizer)
    asr_seconds = perf_counter() - started

    words = _extract_transformers_words(raw_timestamps)
    return {
        "text": text,
        "words": words,
        "asr_seconds": asr_seconds,
        "alignment_fallbacks": [],
        "asr_non_punct_chars": count_non_punct_chars(text),
    }
