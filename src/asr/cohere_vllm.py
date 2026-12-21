"""CUDA Transformers & OpenAI-compatible vLLM ASR backend for Cohere Transcribe 2."""

from __future__ import annotations

import math
import re
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

from src.asr.cohere_guard import (
    ChunkTelemetry,
    GuardThresholds,
    SegmentRun,
    guard_cohere_output,
)
from src.asr.cohere_patch import (
    count_non_punct_chars,
    reset_alignment_fallbacks,
    set_alignment_fallbacks,
)

COHERE_CUDA_MODELS: dict[str, str] = {
    "cohere-2b": "CohereLabs/cohere-transcribe-2.0",
    "cohere-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "cohere-2b-vllm": "CohereLabs/cohere-transcribe-2.0-vllm",
}

DEFAULT_CUDA_CHUNK_BATCH_SIZE = 16


def parse_openai_verbose_words(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize an OpenAI /v1/audio/transcriptions verbose_json response into word dicts."""
    if not isinstance(payload, dict):
        raise ValueError("Expected JSON object in verbose_json response")
    raw_words = payload.get("words")
    if raw_words is None:
        return []
    if not isinstance(raw_words, list):
        raise ValueError("Expected 'words' to be a list in verbose_json response")
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_words):
        if not isinstance(item, dict):
            raise ValueError(f"Malformed word entry at index {idx} in verbose_json response")
        raw_start = item.get("start")
        raw_end = item.get("end")
        if raw_start is None or raw_end is None:
            continue
        if (
            isinstance(raw_start, bool)
            or isinstance(raw_end, bool)
            or not isinstance(raw_start, (int, float))
            or not isinstance(raw_end, (int, float))
        ):
            raise ValueError(f"Non-numeric timestamp at word index {idx} in verbose_json response")
        start = float(raw_start)
        end = float(raw_end)
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"Non-finite timestamp at word index {idx} in verbose_json response")
        raw_text = item["word"] if "word" in item else item.get("text")
        if raw_text is None or not isinstance(raw_text, str):
            raise ValueError(f"Invalid word text at index {idx} in verbose_json response")
        if not raw_text.strip():
            continue
        text = raw_text
        end = max(start, end)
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
    if not isinstance(payload, dict):
        raise ValueError("Expected JSON object from vLLM transcription endpoint")
    raw_text = payload.get("text")
    if raw_text is not None and not isinstance(raw_text, str):
        raise ValueError("Expected string 'text' field from vLLM transcription endpoint")

    text = raw_text or ""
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
    """Read the resolved Hugging Face weights commit from model config or local snapshot cache."""
    rev = getattr(getattr(model, "config", None), "_commit_hash", None)
    if isinstance(rev, str) and rev.strip():
        return rev.strip()
    # Only inspect the local HF cache when the model object actually names a repo; bare mock objects return None.
    repo_id = getattr(getattr(model, "config", None), "_name_or_path", None) or getattr(model, "name_or_path", None)
    if not isinstance(repo_id, str) or not repo_id.strip():
        return None
    try:
        from huggingface_hub import snapshot_download

        snap_path = snapshot_download(repo_id.strip(), local_files_only=True)
        resolved = Path(snap_path).name.strip()
        if re.fullmatch(r"[0-9a-fA-F]{40}", resolved):
            return resolved.lower()
        return None
    except Exception:
        return None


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
    try:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            device_map=device_map,
            dtype=dtype_map[dtype],
            local_files_only=local_files_only,
        )
    except TypeError:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            device_map=device_map,
            torch_dtype=dtype_map[dtype],
            local_files_only=local_files_only,
        )
    return processor, model, perf_counter() - started


def extract_transformers_words(
    raw_timestamps: Any,
    *,
    strict_timestamps: bool = False,
) -> list[dict[str, Any]]:
    """Normalize Cohere Transformers align_word_timestamps output into [{text, start, end}].

    Supports the official Cohere format:
      [{"chunks": [{"text": "...", "timestamp": (start_sec, end_sec)}, ...]}]
    as well as flat [{"text"/"word": ..., "start": ..., "end": ...}] lists.

    When ``strict_timestamps=True``, raw timestamp values (including ``None``, booleans,
    non-finite numbers, and reversed ``end < start`` pairs) and blank word entries are preserved
    without clamping or dropping so ``cohere_guard`` can reject invalid rerun halves.
    """
    items: list[dict[str, Any]] = []
    if isinstance(raw_timestamps, dict) and isinstance(raw_timestamps.get("chunks"), list):
        items = raw_timestamps["chunks"]
    elif isinstance(raw_timestamps, list):
        for elem in raw_timestamps:
            if isinstance(elem, dict) and isinstance(elem.get("chunks"), list):
                items.extend(elem["chunks"])
            elif isinstance(elem, list):
                items.extend(x for x in elem if isinstance(x, dict))
            elif isinstance(elem, dict):
                items.append(elem)

    words: list[dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        raw_text = entry.get("text", entry.get("word", ""))
        text = "" if raw_text is None else str(raw_text)
        ts = entry.get("timestamp")
        if isinstance(ts, (tuple, list)) and len(ts) == 2:
            start, end = ts[0], ts[1]
        else:
            start, end = entry.get("start"), entry.get("end")
        if strict_timestamps:
            raw_start: Any = float(start) if isinstance(start, (int, float)) and not isinstance(start, bool) else start
            raw_end: Any = float(end) if isinstance(end, (int, float)) and not isinstance(end, bool) else end
            words.append(
                {
                    "text": text,
                    "start": raw_start,
                    "end": raw_end,
                }
            )
            continue
        if start is None or end is None or not text:
            continue
        start_f = float(start)
        end_f = max(start_f, float(end))
        words.append(
            {
                "text": text,
                "start": round(start_f, 4),
                "end": round(end_f, 4),
            }
        )
    return words


def _offset_strict_timestamp(value: Any, offset: float) -> Any:
    """Shift finite numeric timestamps by offset while preserving invalid values verbatim."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        return offset + fval if math.isfinite(fval) else fval
    return value


def _load_cuda_waveform(audio: Path, expected_sr: int) -> Any:
    """Load a 16 kHz mono float32 waveform for CUDA repetition guard slicing."""
    import numpy as np
    import soundfile as sf

    samples, sr = sf.read(str(audio), dtype="float32")
    if int(sr) != int(expected_sr):
        raise ValueError(f"Expected {expected_sr} Hz WAV for CUDA guard, got {sr} Hz")
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _tensor_row_lengths(attention_mask: Any, num_rows: int) -> list[int]:
    """Return integer frame lengths per row from an attention mask tensor or sequence."""
    try:
        sums = attention_mask.sum(-1)
        if hasattr(sums, "tolist"):
            vals = sums.tolist()
            return [int(v) for v in (vals if isinstance(vals, list) else [vals])]
    except Exception:
        pass
    return [0] * num_rows


def _cuda_chunk_telemetry(model: Any, inputs: Any, sequences: Any, num_rows: int) -> list[ChunkTelemetry] | None:
    """Derive generated token count and max-length exhaustion telemetry from generated sequences."""
    gen_cfg = getattr(model, "generation_config", None)
    raw_eos = getattr(gen_cfg, "eos_token_id", None)
    if raw_eos is None:
        raw_eos = getattr(getattr(model, "config", None), "eos_token_id", None)
    eos_ids: set[int] = set()
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in raw_eos if isinstance(x, int))
    if not eos_ids or not hasattr(sequences, "__len__"):
        return None
    max_length = getattr(gen_cfg, "max_length", None)
    max_new_tokens = getattr(gen_cfg, "max_new_tokens", None)
    prompt_len = 0
    dec_ids = inputs.get("decoder_input_ids") if hasattr(inputs, "get") else None
    if dec_ids is not None and hasattr(dec_ids, "shape") and len(dec_ids.shape) >= 2:
        prompt_len = int(dec_ids.shape[-1])
    try:
        rows = sequences.tolist() if hasattr(sequences, "tolist") else list(sequences)
    except Exception:
        return None
    if len(rows) != num_rows:
        return None
    telemetry: list[ChunkTelemetry] = []
    for row in rows:
        seq = list(row)
        tail = seq[prompt_len:] if prompt_len > 0 else seq
        eos_pos = next((idx for idx, tok in enumerate(tail) if tok in eos_ids), None)
        if eos_pos is not None:
            telemetry.append(ChunkTelemetry(generated_tokens=eos_pos, token_budget_reached=False))
        else:
            if max_new_tokens is not None:
                budget_reached = len(tail) >= int(max_new_tokens)
            elif max_length is not None:
                budget_reached = len(seq) >= int(max_length)
            else:
                budget_reached = False
            telemetry.append(ChunkTelemetry(generated_tokens=len(tail), token_budget_reached=budget_reached))
    return telemetry


def _row_has_alignment_issue(entry: Any) -> bool:
    return isinstance(entry, dict) and (
        bool(entry.get("alignment_error")) or bool(entry.get("unaligned_words"))
    )


def _batch_row_count(inputs: Any) -> int:
    """Return the batch row count of tokenized Cohere processor inputs, defaulting to 1 for mocks."""
    if not hasattr(inputs, "get"):
        return 1
    for key in ("attention_mask", "input_features"):
        val = inputs.get(key)
        shape = getattr(val, "shape", None)
        if shape is not None and len(shape) >= 1:
            return max(1, int(shape[0]))
    return 1


def _slice_batch_inputs(inputs: Any, start: int, end: int, total_rows: int) -> Any:
    """Slice batch tensors for rows ``[start:end]``, omitting chunk-index metadata for standalone micro-batches."""
    sliced: dict[str, Any] = {}
    for key, val in inputs.items():
        if key == "audio_chunk_index":
            continue
        shape = getattr(val, "shape", None)
        if shape is not None and len(shape) >= 1 and int(shape[0]) == total_rows:
            sliced[key] = val[start:end]
        elif isinstance(val, (list, tuple)) and len(val) == total_rows:
            sliced[key] = list(val[start:end])
        else:
            sliced[key] = val
    try:
        return type(inputs)(sliced)
    except Exception:
        return dict(sliced)


def _normalize_per_row_entries(raw_per_row: Any, count: int) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    if isinstance(raw_per_row, dict):
        items = [raw_per_row]
    elif isinstance(raw_per_row, list):
        items = [e if isinstance(e, dict) else {"chunks": []} for e in raw_per_row[:count]]
    else:
        items = []
    while len(items) < count:
        items.append({"chunks": []})
    return items


def _cuda_generate_per_chunk(
    processor: Any,
    model: Any,
    audio_input: Any,
    *,
    transcript_mode: str,
    language: str,
    total_duration_seconds: float,
    max_chunks_per_batch: int = DEFAULT_CUDA_CHUNK_BATCH_SIZE,
    strict_timestamps: bool = False,
) -> tuple[str, list[dict[str, Any]], list[ChunkTelemetry] | None, list[dict[str, Any]], float]:
    """Run Cohere Transformers generate + per-chunk word alignment, micro-batching long inputs."""
    import torch

    started = perf_counter()
    inputs = processor.apply_transcription_request(
        audio_input,
        language=language,
        transcript_mode=transcript_mode,
    )
    aci = inputs.get("audio_chunk_index")
    num_rows = _batch_row_count(inputs)
    batch_size = max(1, int(max_chunks_per_batch))

    if num_rows <= batch_size:
        inputs_gpu = inputs.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            outputs = model.generate(**inputs_gpu, return_alignment_logits=True)

        sequences = getattr(outputs, "sequences", outputs)
        decoded_rows = processor.decode(sequences, skip_special_tokens=True)
        row_texts = [decoded_rows] if isinstance(decoded_rows, str) else [str(t) for t in decoded_rows]
        raw_per_row = processor.align_word_timestamps(
            row_texts,
            outputs.alignment_logits,
            inputs_gpu["attention_mask"],
            language=language,
        )
        row_entries = _normalize_per_row_entries(raw_per_row, len(row_texts))
        telemetry = _cuda_chunk_telemetry(model, inputs, sequences, len(row_texts))
        if aci is not None and len(row_texts) > 1:
            full_decoded = processor.decode(sequences, skip_special_tokens=True, audio_chunk_index=aci)
            reassembled_text: str | None = (
                str(full_decoded[0]) if isinstance(full_decoded, list) and full_decoded else None
            )
        else:
            reassembled_text = None
    else:
        row_texts = []
        row_entries = []
        tel_items: list[ChunkTelemetry] = []
        tel_complete = True
        for start in range(0, num_rows, batch_size):
            end = min(start + batch_size, num_rows)
            sub_inputs = _slice_batch_inputs(inputs, start, end, num_rows)
            sub_gpu = sub_inputs.to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                sub_outputs = model.generate(**sub_gpu, return_alignment_logits=True)
            sub_seqs = getattr(sub_outputs, "sequences", sub_outputs)
            sub_decoded = processor.decode(sub_seqs, skip_special_tokens=True)
            sub_texts = [sub_decoded] if isinstance(sub_decoded, str) else [str(t) for t in sub_decoded]
            sub_raw = processor.align_word_timestamps(
                sub_texts,
                sub_outputs.alignment_logits,
                sub_gpu["attention_mask"],
                language=language,
            )
            row_texts.extend(sub_texts)
            row_entries.extend(_normalize_per_row_entries(sub_raw, len(sub_texts)))
            sub_tel = _cuda_chunk_telemetry(model, sub_inputs, sub_seqs, len(sub_texts))
            if sub_tel is None:
                tel_complete = False
            else:
                tel_items.extend(sub_tel)
            del sub_gpu, sub_outputs
        telemetry = tel_items if tel_complete and len(tel_items) == len(row_texts) else None
        reassembled_text = None
    elapsed = perf_counter() - started

    feat_ext = getattr(processor, "feature_extractor", None)
    sample_rate = int(getattr(feat_ext, "sampling_rate", 16000) or 16000)
    hop_length = int(getattr(feat_ext, "hop_length", 160) or 160)
    hop_duration = hop_length / float(sample_rate)
    lengths = _tensor_row_lengths(inputs["attention_mask"], len(row_texts))

    segments: list[dict[str, Any]] = []
    fallbacks: list[dict[str, Any]] = []
    offset = 0.0
    for r_idx, text_row in enumerate(row_texts):
        frame_count = lengths[r_idx] if r_idx < len(lengths) else 0
        dur = frame_count * hop_duration if frame_count > 0 else max(0.0, total_duration_seconds - offset)
        start_sec = round(min(total_duration_seconds, offset), 4)
        end_sec = round(
            total_duration_seconds if r_idx == len(row_texts) - 1 else min(total_duration_seconds, offset + dur),
            4,
        )
        end_sec = max(start_sec, end_sec)
        entry = row_entries[r_idx] if r_idx < len(row_entries) else {"chunks": []}
        local_words = extract_transformers_words(
            [entry] if isinstance(entry, dict) else entry,
            strict_timestamps=strict_timestamps,
        )
        if strict_timestamps:
            global_words = [
                {
                    "word": w["text"],
                    "text": w["text"],
                    "start": _offset_strict_timestamp(w["start"], start_sec),
                    "end": _offset_strict_timestamp(w["end"], start_sec),
                }
                for w in local_words
            ]
        else:
            global_words = [
                {
                    "word": w["text"],
                    "text": w["text"],
                    "start": round(start_sec + float(w["start"]), 4),
                    "end": round(start_sec + float(w["end"]), 4),
                }
                for w in local_words
            ]
        segments.append(
            {
                "start": start_sec,
                "end": end_sec,
                "text": text_row.strip(),
                "words": global_words,
            }
        )
        if _row_has_alignment_issue(entry):
            fallbacks.append({"offset": start_sec, "chunk_index": r_idx, "error": entry.get("alignment_error")})
        offset += dur

    sep = "" if language in ("ja", "zh") else " "
    full_text = reassembled_text if reassembled_text is not None else sep.join(s["text"] for s in segments if s["text"])
    return full_text, segments, telemetry, fallbacks, elapsed


def transcribe_cohere_transformers_cuda(
    processor: Any,
    model: Any,
    audio: Path,
    *,
    transcript_mode: str = "clean",
    language: str = "zh",
    cohere_guard: GuardThresholds | None = None,
    max_chunks_per_batch: int = DEFAULT_CUDA_CHUNK_BATCH_SIZE,
) -> dict[str, Any]:
    """Run Cohere Transcribe 2 via Transformers on CUDA with 10ms word-level timestamps.

    When ``cohere_guard`` is ``None`` (the default), runs single-pass inference (micro-batching chunks
    whenever batch row count exceeds ``max_chunks_per_batch`` to stay under cuDNN 32-bit index limits).
    When ``cohere_guard`` is provided, checks each processor chunk with ``guard_cohere_output`` and
    re-runs suspicious chunks in two sample-exact halves using the same CUDA model.
    """
    import torch

    batch_size = max(1, int(max_chunks_per_batch))
    if cohere_guard is None:
        started = perf_counter()
        inputs = processor.apply_transcription_request(
            str(audio),
            language=language,
            transcript_mode=transcript_mode,
        )
        num_rows = _batch_row_count(inputs)
        if num_rows <= batch_size:
            inputs = inputs.to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                outputs = model.generate(**inputs, return_alignment_logits=True)

            sequences = getattr(outputs, "sequences", outputs)
            audio_chunk_index = inputs.get("audio_chunk_index")
            decode_kwargs: dict[str, Any] = {"skip_special_tokens": True}
            if audio_chunk_index is not None:
                decode_kwargs["audio_chunk_index"] = audio_chunk_index

            decoded = processor.decode(sequences, **decode_kwargs)
            transcripts = decoded if isinstance(decoded, list) else [str(decoded)]
            text = str(transcripts[0]) if transcripts else ""

            align_kwargs: dict[str, Any] = {"language": language}
            if audio_chunk_index is not None:
                align_kwargs["audio_chunk_index"] = audio_chunk_index
            raw_timestamps = processor.align_word_timestamps(
                transcripts,
                outputs.alignment_logits,
                inputs["attention_mask"],
                **align_kwargs,
            )
            asr_seconds = perf_counter() - started

            words = extract_transformers_words(raw_timestamps)
            return {
                "text": text,
                "words": words,
                "asr_seconds": asr_seconds,
                "alignment_fallbacks": [],
                "asr_non_punct_chars": count_non_punct_chars(text),
            }

        row_texts: list[str] = []
        row_entries: list[dict[str, Any]] = []
        for start in range(0, num_rows, batch_size):
            end = min(start + batch_size, num_rows)
            sub_inputs = _slice_batch_inputs(inputs, start, end, num_rows)
            sub_gpu = sub_inputs.to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                sub_outputs = model.generate(**sub_gpu, return_alignment_logits=True)
            sub_seqs = getattr(sub_outputs, "sequences", sub_outputs)
            sub_decoded = processor.decode(sub_seqs, skip_special_tokens=True)
            sub_texts = [sub_decoded] if isinstance(sub_decoded, str) else [str(t) for t in sub_decoded]
            sub_raw = processor.align_word_timestamps(
                sub_texts,
                sub_outputs.alignment_logits,
                sub_gpu["attention_mask"],
                language=language,
            )
            row_texts.extend(sub_texts)
            row_entries.extend(_normalize_per_row_entries(sub_raw, len(sub_texts)))
            del sub_gpu, sub_outputs
        asr_seconds = perf_counter() - started

        feat_ext = getattr(processor, "feature_extractor", None)
        sample_rate = int(getattr(feat_ext, "sampling_rate", 16000) or 16000)
        hop_length = int(getattr(feat_ext, "hop_length", 160) or 160)
        hop_duration = hop_length / float(sample_rate)
        lengths = _tensor_row_lengths(inputs["attention_mask"], len(row_texts))

        words: list[dict[str, Any]] = []
        offset = 0.0
        for r_idx, _ in enumerate(row_texts):
            entry = row_entries[r_idx] if r_idx < len(row_entries) else {"chunks": []}
            for w in extract_transformers_words([entry] if isinstance(entry, dict) else entry):
                words.append(
                    {
                        "text": w["text"],
                        "start": round(offset + float(w["start"]), 4),
                        "end": round(offset + float(w["end"]), 4),
                    }
                )
            frame_count = lengths[r_idx] if r_idx < len(lengths) else 0
            offset += frame_count * hop_duration

        sep = "" if language in ("ja", "zh") else " "
        text = sep.join(t.strip() for t in row_texts if t.strip())
        return {
            "text": text,
            "words": words,
            "asr_seconds": asr_seconds,
            "alignment_fallbacks": [],
            "asr_non_punct_chars": count_non_punct_chars(text),
        }

    thresholds = cohere_guard.validated()
    feat_ext = getattr(processor, "feature_extractor", None)
    sample_rate = int(getattr(feat_ext, "sampling_rate", 16000) or 16000)

    guard_load_started = perf_counter()
    samples = _load_cuda_waveform(audio, sample_rate)
    waveform_load_seconds = perf_counter() - guard_load_started
    total_duration_seconds = float(len(samples)) / float(sample_rate) if len(samples) else 0.0

    full_text, segments, telemetry, base_fallbacks, initial_asr_seconds = _cuda_generate_per_chunk(
        processor,
        model,
        samples,
        transcript_mode=transcript_mode,
        language=language,
        total_duration_seconds=total_duration_seconds,
        max_chunks_per_batch=batch_size,
    )
    asr_obj = SimpleNamespace(text=full_text, segments=segments)

    def _transcribe_half(segment_samples: Any) -> SegmentRun:
        half_dur = float(len(segment_samples)) / float(sample_rate)
        h_text, h_segments, h_tel, h_fallbacks, h_sec = _cuda_generate_per_chunk(
            processor,
            model,
            segment_samples,
            transcript_mode=transcript_mode,
            language=language,
            total_duration_seconds=half_dur,
            max_chunks_per_batch=batch_size,
            strict_timestamps=True,
        )
        reset_alignment_fallbacks()
        if h_fallbacks:
            set_alignment_fallbacks(h_fallbacks)
        return SegmentRun(SimpleNamespace(text=h_text, segments=h_segments), h_sec, h_tel)

    reset_alignment_fallbacks()
    if base_fallbacks:
        set_alignment_fallbacks(base_fallbacks)
    guard_started = perf_counter()
    try:
        outcome = guard_cohere_output(
            asr_obj,
            samples=samples,
            sample_rate=sample_rate,
            language=language,
            thresholds=thresholds,
            transcribe=_transcribe_half,
            telemetry=telemetry,
        )
    finally:
        reset_alignment_fallbacks()

    overhead_seconds = round(
        max(0.0, waveform_load_seconds + (perf_counter() - guard_started) - outcome.rerun_seconds),
        4,
    )
    outcome.overhead_seconds = overhead_seconds
    outcome.report["seconds"]["guard_overhead"] = overhead_seconds
    outcome.report["seconds"]["guard_total"] = round(outcome.rerun_seconds + overhead_seconds, 4)

    words = [
        {"text": w["text"], "start": float(w["start"]), "end": float(w["end"])}
        for seg in outcome.segments
        for w in seg.get("words", [])
    ]
    total_asr_seconds = initial_asr_seconds + outcome.rerun_seconds + overhead_seconds
    return {
        "text": outcome.text,
        "words": words,
        "asr_seconds": total_asr_seconds,
        "alignment_fallbacks": outcome.alignment_fallbacks,
        "asr_non_punct_chars": count_non_punct_chars(outcome.text),
        "cohere_guard": outcome.report,
    }
