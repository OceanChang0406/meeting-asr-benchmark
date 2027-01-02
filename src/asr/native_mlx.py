"""Offline M4 backends. Run this file in the model's isolated MLX environment."""

from __future__ import annotations

import os
import hashlib
import json
import math
import re
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

MOSS = "moss-0.9b-mlx-8bit"
QWEN = "qwen3-asr-1.7b-mlx"
TURN = re.compile(r"\[(\d+(?:\.\d+)?)\]\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]", re.S)


# Allow word-like event tags but never a stray bracket or numeric control field.
MOSS_WORDS = re.compile(r"(?:[^\[\]]|\[(?![Ss]\s*\d)[^\W\d_][\w -]*\])+")
CHUNK_EPSILON = 1e-6


def _validate_qwen(raw: dict[str, Any], duration: float) -> None:
    from src.eval.metrics import normalize_eval_text

    chunks = raw.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Missing Qwen chunks")
    end = 0.0
    for part in chunks:
        if not isinstance(part, dict) or not isinstance(part.get("text"), str):
            raise ValueError("Malformed Qwen chunk")
        if part.get("truncated", False) is not False or part.get("finish_reason") != "eos":
            raise ValueError("Incomplete Qwen chunk")
        start, stop = part.get("start"), part.get("end")
        if not all(type(t) in (int, float) and math.isfinite(t) for t in (start, stop)):
            raise ValueError("Invalid Qwen timestamp")
        if not 0 <= start < stop <= duration + CHUNK_EPSILON or abs(start - end) > CHUNK_EPSILON:
            raise ValueError("Invalid or discontinuous Qwen interval")
        end = stop
    if abs(end - duration) > CHUNK_EPSILON:
        raise ValueError("Incomplete Qwen audio coverage")
    if normalize_eval_text("".join(c["text"] for c in chunks)) != normalize_eval_text(raw["text"]):
        raise ValueError("Qwen chunks disagree with transcript")


def prediction(backend: str, raw: dict[str, Any], duration: float) -> dict[str, Any]:
    from src.asr.cohere_guard import longest_phrase_repeat, longest_same_char_run

    from src.eval.metrics import normalize_eval_text

    text = raw.get("text") if isinstance(raw, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty ASR output")
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid audio duration")
    if backend == QWEN:
        if raw.get("truncated") is not False or raw.get("finish_reason") != "eos":
            raise ValueError("Incomplete Qwen generation")
        _validate_qwen(raw, duration)
        result = {"text": text, "text_only": True}
    elif backend == MOSS:
        if not all(type(raw.get(k)) is int and raw[k] > 0 for k in ("generation_tokens", "max_tokens")):
            raise ValueError("Invalid MOSS token counts")
        if raw["generation_tokens"] >= raw["max_tokens"]:
            raise ValueError("MOSS token limit reached")
        turns = []
        cursor = clipped = 0
        for match in TURN.finditer(text):
            start, speaker, words, end = match.groups()
            if text[cursor:match.start()].strip() or not words.strip() or not MOSS_WORDS.fullmatch(words):
                raise ValueError("Malformed MOSS turn")
            cursor = match.end()
            if not 0 <= float(start) < min(float(end), duration) or float(end) > duration + 0.05 + CHUNK_EPSILON:
                raise ValueError("Invalid MOSS time interval")
            clipped += int(float(end) > duration)
            turns.append(dict(start=float(start), end=min(duration, float(end)), speaker=speaker, text=words.strip()))
        if not turns or text[cursor:].strip():
            raise ValueError("Unparsed MOSS output")
        turns.sort(key=lambda turn: (turn["start"], turn["end"]))
        result = dict(turns=turns, clipped_ends=clipped, speaker_count=len({t["speaker"] for t in turns}))
        text = "".join(t["text"] for t in turns)
    else:
        raise ValueError("Unknown native backend")
    signal = normalize_eval_text(text)
    if not signal:
        raise ValueError("No scorable speech")
    run = longest_same_char_run(signal)
    repeat, _ = longest_phrase_repeat(signal)
    result.update(max_char_run=run, max_phrase_repeat=repeat, repetition_warning=run > 10 or repeat > 5)
    return result


def run_native(backend: str, audio: Path, duration: float, model: Path, python: Path) -> dict[str, Any]:
    if not model.is_dir() or not python.is_file():
        raise ValueError("Expected local model directory and Python executable")
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid audio duration")
    timeout = max(600, math.ceil(duration * 3))
    try:
        proc = subprocess.run(
            [str(python.absolute()), "-I", "-B", __file__, backend, str(model.resolve()), str(audio.resolve())],
            stdout=subprocess.PIPE, check=True, timeout=timeout,
        )
        result = json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Native MLX worker timed out after {timeout} seconds") from None
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Native MLX worker exited with status {exc.returncode}") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("Invalid native MLX worker JSON") from None
    if not isinstance(result, dict) or not isinstance(result.get("raw_output"), dict):
        raise ValueError("Missing native MLX worker output")
    result.update(prediction(backend, result["raw_output"], duration))
    return result


def generate(backend: str, model: Path, audio: str) -> dict[str, Any]:
    import mlx.core as mx

    if mx.default_device() != mx.gpu:
        raise RuntimeError("Expected Metal GPU")
    config = json.loads((model / "config.json").read_text())
    files = sorted(p for p in model.iterdir() if p.suffix in {".safetensors", ".json", ".txt"})
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("Missing local weights")
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as handle:
            digest.update(path.name.encode() + b"\0" + hashlib.file_digest(handle, "sha256").digest())
    start = time.perf_counter()
    if backend == MOSS:
        quant = config.get("quantization") if isinstance(config, dict) else None
        if (not isinstance(quant, dict) or type(quant.get("bits")) is not int
                or quant["bits"] != 8 or config.get("model_type") != "moss_transcribe_diarize"):
            raise ValueError("Expected MOSS 8-bit")
        from moss_transcribe_diarize.mlx.model import load_model

        package = "moss-transcribe-diarize"
        settings = dict(max_tokens=32768, temperature=0.0, top_p=1.0, top_k=0)
        engine = load_model(str(model), strict=True)
        ready = time.perf_counter()
        out = engine.generate(audio, **settings)
        raw = dict(text=out.text, generation_tokens=out.generation_tokens, max_tokens=settings["max_tokens"])
    elif backend == QWEN:
        from mlx_qwen3_asr import Session

        package = "mlx-qwen3-asr"
        settings = dict(language="Chinese", context="", return_timestamps=False, return_chunks=True)
        engine = Session(str(model), dtype=mx.float16)
        if engine.config.text_config.hidden_size != 2048 or engine.config.audio_config.encoder_layers != 24:
            raise ValueError("Expected Qwen3-ASR 1.7B")
        ready = time.perf_counter()
        out = engine.transcribe(audio, **settings)
        raw = dict(text=out.text, chunks=out.chunks or [], truncated=out.truncated, finish_reason=out.finish_reason)
        settings["dtype"] = "float16"
    else:
        raise ValueError("Unsupported model")
    return dict(processing_seconds=time.perf_counter() - ready, load_seconds=ready - start,
                peak_mlx_bytes=mx.get_peak_memory(), worker_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                models={backend: digest.hexdigest()}, settings=settings, runtime={package: version(package), "mlx": version("mlx")},
                raw_output=raw)


if __name__ == "__main__":
    # Keep native library writes to fd 1 out of the JSON response.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as response:
        os.dup2(2, 1)
        payload = generate(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
        print(json.dumps(payload, allow_nan=False), file=response)
