"""Opt-in repetition guard for the MLX and CUDA Cohere Transcribe backends.

mlx-audio decodes each chunk of at most 35 seconds greedily with a 1024-token budget. On rare
chunks the decoder falls into a repetition loop and only stops once the budget is exhausted; the
linear CTC fallback then spreads hundreds of identical characters across the chunk. The guard reads
per-chunk decode telemetry, re-runs only suspicious chunks as two sample-exact halves through the
same model and decode settings, and adopts a replacement only when both halves pass the format,
quality and timestamp checks and the joined result passes them again within the window's time
budget; anything odd about a half reverts the whole window and flags it for review. With the guard
disabled nothing here runs and the output stays byte-compatible with the published baseline.

Nothing in this module logs transcript text: every report holds counts, lengths and time ranges.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Callable

import numpy as np

from src.asr.cohere_patch import get_alignment_fallbacks, reset_alignment_fallbacks, set_alignment_fallbacks

DEFAULT_MAX_SAME_CHAR_RUN = 10
DEFAULT_MAX_PHRASE_REPEAT = 5
DEFAULT_MAX_CHARS_PER_SECOND = 12.0
DEFAULT_MAX_RERUN_WINDOWS = 4
DEFAULT_MAX_RERUN_RATIO = 0.25
DEFAULT_RERUN_TIMEOUT_SECONDS = 60.0
MAX_PHRASE_LEN = 8
MAX_CHUNK_SECONDS = 35
TIMESTAMP_TOLERANCE_SECONDS = 0.02
TIME_RESOLUTION_SECONDS = 0.001  # word times are rounded to the millisecond when halves are merged

STATUS_NOT_TRIGGERED = "not_triggered"
STATUS_CANDIDATE_ONLY = "candidate_only"
STATUS_ADOPTED = "adopted"
STATUS_REVERTED = "reverted"
STATUS_BUDGET_WINDOWS = "budget_skipped_windows"
STATUS_BUDGET_RATIO = "budget_skipped_ratio"


@dataclass(frozen=True)
class GuardThresholds:
    """Effective guard settings. Passing an instance enables the guard for one transcription."""

    max_same_char_run: int = DEFAULT_MAX_SAME_CHAR_RUN
    max_phrase_repeat: int = DEFAULT_MAX_PHRASE_REPEAT
    max_chars_per_second: float = DEFAULT_MAX_CHARS_PER_SECOND
    max_rerun_windows: int = DEFAULT_MAX_RERUN_WINDOWS
    max_rerun_ratio: float = DEFAULT_MAX_RERUN_RATIO
    rerun_timeout_seconds: float = DEFAULT_RERUN_TIMEOUT_SECONDS

    def validated(self) -> GuardThresholds:
        """Return self after checking every limit is usable, so a bad value fails before inference."""
        if self.max_same_char_run < 2 or self.max_phrase_repeat < 2:
            raise ValueError("Repetition thresholds must be at least 2")
        if not (math.isfinite(self.max_chars_per_second) and self.max_chars_per_second > 0):
            raise ValueError("max_chars_per_second must be a positive number")
        if self.max_rerun_windows < 0:
            raise ValueError("max_rerun_windows must be >= 0")
        if not (math.isfinite(self.max_rerun_ratio) and 0.0 <= self.max_rerun_ratio <= 1.0):
            raise ValueError("max_rerun_ratio must be within [0, 1]")
        if not (math.isfinite(self.rerun_timeout_seconds) and self.rerun_timeout_seconds > 0):
            raise ValueError("rerun_timeout_seconds must be a positive number")
        return self

    def as_report(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChunkTelemetry:
    """Decode telemetry of one chunk. ``None`` means the value could not be observed."""

    generated_tokens: int | None = None
    token_budget_reached: bool | None = None


@dataclass(frozen=True)
class SegmentRun:
    """One sub-inference over a sample-exact slice of a chunk, as produced by the ``transcribe`` callback."""

    result: Any
    seconds: float
    telemetry: list[ChunkTelemetry] | None


@dataclass
class GuardOutcome:
    """Guarded segments plus everything the pipeline and the report need to stay consistent.

    ``rerun_seconds`` is sub-inference time only. ``overhead_seconds`` is everything else the guard
    spent (re-reading the audio, scanning chunks, validating and splicing), so the guard costs exactly
    ``rerun_seconds + overhead_seconds`` and neither part is counted twice.
    """

    segments: list[dict[str, Any]]
    text: str
    rerun_seconds: float
    alignment_fallbacks: list[dict[str, Any]]
    report: dict[str, Any]
    overhead_seconds: float = 0.0


def signal_text(text: str) -> str:
    """Case-folded letters and digits after NFKC: punctuation, spaces and symbols never carry repetition."""
    return "".join(
        char.casefold()
        for char in unicodedata.normalize("NFKC", text)
        if unicodedata.category(char)[0] in ("L", "N")
    )


def longest_same_char_run(text: str) -> int:
    best = current = 0
    previous = None
    for char in text:
        current = current + 1 if char == previous else 1
        previous = char
        best = max(best, current)
    return best


def longest_phrase_repeat(text: str, max_phrase_len: int = MAX_PHRASE_LEN) -> tuple[int, int]:
    """Return (count, length) of the longest back-to-back, non-overlapping repetition of a 2..max_phrase_len character phrase.

    Every position is a candidate start, including a position inside an earlier repetition of another
    phrase: when "aaa" is followed by five "ab", the "ab" run counts from its own first occurrence.
    The scan is linear in the text length for each phrase length.
    """
    best_count = 1 if text else 0
    best_len = 0
    size = len(text)
    for length in range(2, max_phrase_len + 1):
        if 2 * length > size:
            break
        # run[index]: how many consecutive positions from index on equal the position ``length`` further on
        run = [0] * (size - length + 1)
        for index in range(size - length - 1, -1, -1):
            run[index] = run[index + 1] + 1 if text[index] == text[index + length] else 0
        for start in range(size - 2 * length + 1):
            if run[start] >= length:
                count = run[start] // length + 1
                if count > best_count:
                    best_count, best_len = count, length
    return best_count, best_len


def chunk_signals(
    text: str,
    duration_seconds: float,
    telemetry: ChunkTelemetry | None = None,
    *,
    ctc_fallback: bool = False,
) -> dict[str, Any]:
    """Measure every candidate signal of one chunk. Unobservable values are reported as ``None``."""
    normalized = signal_text(text)
    chars = len(normalized)
    rate = chars / duration_seconds if duration_seconds > 0 else None
    repeat_count, phrase_len = longest_phrase_repeat(normalized)
    return {
        "chars": chars,
        "same_char_run": longest_same_char_run(normalized),
        "phrase_repeat": repeat_count,
        "phrase_len": phrase_len,
        "chars_per_second": round(rate, 4) if rate is not None else None,
        "generated_tokens": telemetry.generated_tokens if telemetry is not None else None,
        "token_budget_reached": telemetry.token_budget_reached if telemetry is not None else None,
        "ctc_fallback": bool(ctc_fallback),
    }


def classify_signals(
    signals: dict[str, Any],
    thresholds: GuardThresholds,
) -> tuple[list[str], list[str]]:
    """Split a chunk's signals into strong reasons (a rerun on their own) and auxiliary ones (context only)."""
    strong: list[str] = []
    auxiliary: list[str] = []
    if signals["same_char_run"] >= thresholds.max_same_char_run:
        strong.append("same_char_run")
    if signals["phrase_repeat"] >= thresholds.max_phrase_repeat:
        strong.append("phrase_repeat")
    if signals["token_budget_reached"] is True:
        strong.append("token_budget")
    rate = signals["chars_per_second"]
    if rate is not None and rate > thresholds.max_chars_per_second:
        auxiliary.append("chars_per_second")
    if signals["ctc_fallback"]:
        auxiliary.append("ctc_capacity")
    return strong, auxiliary


def should_rerun(strong: list[str], auxiliary: list[str]) -> bool:
    """One strong signal, or two auxiliary signals together, schedule a chunk for a rerun."""
    return bool(strong) or len(auxiliary) >= 2


def cohere_chunk_boundaries(samples: Any, sample_rate: int) -> list[tuple[int, int]]:
    """Estimate the sample spans mlx-audio ``generate`` decodes as separate chunks.

    This mirrors only the upstream chunking rule, not the decoder: chunks of at most 35 seconds whose
    boundary is the quietest 0.1 second window on the 0.1 second grid inside the last 5 seconds. The
    real ranges always come from the finished ``generate`` result; this estimate lets diagnostics mark
    chunk boundaries for predictions that were produced without the guard.
    """
    waveform = np.asarray(samples, dtype=np.float32)
    total = int(waveform.shape[0])
    chunk_size, search_size, window = MAX_CHUNK_SECONDS * sample_rate, 5 * sample_rate, 1600
    spans: list[tuple[int, int]] = []
    position = 0
    while position < total:
        end = min(position + chunk_size, total)
        if end < total:
            candidates = list(range(end - search_size, end - window, window))
            energy = [float(np.mean(np.square(waveform[i : i + window]))) for i in candidates]
            end = candidates[int(np.argmin(energy))]
        spans.append((position, end))
        position = end
    return spans


def _mlx_last_token(logits: Any) -> int:
    import mlx.core as mx

    return int(mx.argmax(logits[:, -1], axis=-1).item())


def _eos_token_id(model: Any) -> int | None:
    eos = getattr(getattr(model, "config", None), "eos_token_id", None)
    return int(eos) if isinstance(eos, int) else None


class DecodeObserver:
    """Per-chunk token telemetry for mlx-audio Cohere v2 ``generate`` without touching the decoder.

    ``generate`` calls ``model.decode`` once per decoding step and builds a fresh KV cache for every
    chunk, so grouping calls by cache identity gives the exact chunk and step counts. The token the
    decoder is about to take is the argmax of the returned logits: an EOS ends the chunk early, and
    no EOS means the token budget was exhausted. Any surprise marks the observer failed, and the
    caller then reports token telemetry as unknown instead of guessing.
    """

    def __init__(
        self,
        model: Any,
        *,
        last_token: Callable[[Any], int] | None = None,
    ) -> None:
        self._model = model
        self._eos_token_id = _eos_token_id(model)
        self._last_token = last_token or _mlx_last_token
        self._original: Callable[..., Any] | None = None
        self._last_cache: Any = None
        # Without the EOS id "no EOS" would be a guess, so the caller reports telemetry as unknown.
        self.failed = self._eos_token_id is None
        self.steps_per_chunk: list[int] = []
        self.eos_per_chunk: list[bool] = []

    def __enter__(self) -> DecodeObserver:
        attrs = getattr(self._model, "__dict__", {})
        self._had_decode = "decode" in attrs
        self._instance_decode = attrs.get("decode")
        original = getattr(self._model, "decode", None)
        if callable(original):
            try:
                self._model.decode = self._observed
                self._original = original
            except Exception:
                self.failed = True
        else:
            self.failed = True
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._original is not None:
            try:
                if self._had_decode:
                    self._model.decode = self._instance_decode
                else:
                    del self._model.decode  # reveal the class method again
            except Exception:
                self._model.decode = self._original
            self._original = None

    def _observed(self, ids: Any, memory: Any, valid: Any, cache: Any) -> Any:
        logits = self._original(ids, memory, valid, cache)
        try:
            if cache is not self._last_cache:
                self._last_cache = cache
                self.steps_per_chunk.append(0)
                self.eos_per_chunk.append(False)
            self.steps_per_chunk[-1] += 1
            if self._eos_token_id is not None and self._last_token(logits) == self._eos_token_id:
                self.eos_per_chunk[-1] = True
        except Exception:
            self.failed = True
        return logits

    def telemetry(self, chunk_count: int) -> list[ChunkTelemetry] | None:
        """Per-chunk telemetry, or ``None`` when exactly ``chunk_count`` chunks were not observed."""
        if self.failed or len(self.steps_per_chunk) != chunk_count:
            return None
        return [
            ChunkTelemetry(generated_tokens=steps - 1 if eos else steps, token_budget_reached=not eos)
            for steps, eos in zip(self.steps_per_chunk, self.eos_per_chunk)
        ]


def _rms(samples: Any) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(samples, dtype=np.float64)))))


def is_silent(samples: Any, reference_rms: float) -> bool:
    """Heuristic silence test, used only to tell an empty half that is quiet from one that dropped speech."""
    return _rms(samples) < max(1e-4, 0.05 * reference_rms)


def infer_separator(text: str, segments: list[dict[str, Any]]) -> str:
    """Recover the separator ``generate`` used between chunk texts (empty for Chinese and Japanese)."""
    if len(segments) > 1:
        joined = sum(len(str(segment.get("text", ""))) for segment in segments)
        return " " if len(text) - joined == len(segments) - 1 else ""
    return ""


_HALF_FAILURE_ORDER = ("invalid_words", "blank_words", "invalid_timestamps", "unordered_timestamps")


def _word_time(word: Any, key: str) -> float:
    """A word timestamp as a float. A missing, ``None`` or non-numeric value raises ValueError."""
    try:
        value = word.get(key)
    except AttributeError:
        raise ValueError(f"word.{key}: word is not a mapping") from None
    if value is None or isinstance(value, bool):
        raise ValueError(f"word.{key}: missing")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"word.{key}: not a number") from None


def parse_half_words(result: Any, duration_seconds: float) -> tuple[list[dict[str, Any]], list[str]]:
    """Words of one re-run half, with timestamps local to the half and never outside it.

    A timestamp up to the tolerance outside the half is pulled back onto its border. Anything further
    out, a non-finite time, a missing or non-numeric field, blank word text or an unexpected structure
    is reported as a named failure; odd model output never raises from here.
    """
    failures: set[str] = set()
    raw_words: list[Any] = []
    try:
        for segment in list(getattr(result, "segments", None) or []):
            raw_words.extend(list(segment.get("words", None) or []))
    except Exception:
        failures.add("invalid_words")
    words: list[dict[str, Any]] = []
    for word in raw_words:
        try:
            text = str(word.get("text", word.get("word", "")))
            start, end = _word_time(word, "start"), _word_time(word, "end")
        except (AttributeError, ValueError):  # not a mapping, or a missing / non-numeric field
            failures.add("invalid_words")
            continue
        if not text.strip():
            failures.add("blank_words")
        legal = (
            math.isfinite(start)
            and math.isfinite(end)
            and end >= start
            and start >= -TIMESTAMP_TOLERANCE_SECONDS
            and end <= duration_seconds + TIMESTAMP_TOLERANCE_SECONDS
        )
        if not legal:
            failures.add("invalid_timestamps")
            start = end = 0.0
        else:
            start, end = min(max(start, 0.0), duration_seconds), min(max(end, start), duration_seconds)
        if words and start < words[-1]["start"]:
            failures.add("unordered_timestamps")
        words.append({"text": text, "start": start, "end": end})
    return words, [name for name in _HALF_FAILURE_ORDER if name in failures]


def words_match_text(words: list[dict[str, Any]], text: str) -> bool:
    """True when the words carry exactly the letters and digits of the ASR text; punctuation may differ."""
    return signal_text("".join(word["text"] for word in words)) == signal_text(text)


def half_failures(
    result: Any,
    *,
    duration_seconds: float,
    thresholds: GuardThresholds,
    telemetry: ChunkTelemetry | None = None,
    ctc_fallback: bool = False,
    silent: bool = False,
) -> tuple[list[str], dict[str, Any], list[dict[str, Any]]]:
    """Format, quality and timestamp checks for one re-run half. An empty failure list means it may be adopted.

    The same signals decide as for an original chunk, including the CTC fallback the half itself needed,
    so a half that would itself be scheduled for a re-run is not adopted.
    """
    words, failures = parse_half_words(result, duration_seconds)
    text = str(getattr(result, "text", "") or "")
    signals = chunk_signals(text, duration_seconds, telemetry, ctc_fallback=ctc_fallback)
    strong, auxiliary = classify_signals(signals, thresholds)
    if strong:
        failures.append("still_repeating")
    elif len(auxiliary) >= 2:
        failures.append("still_suspect")
    if signals["chars"] == 0 and not silent:
        failures.append("missing_segment")
    if signals["chars"] > 0 and not words:
        failures.append("missing_words")
    if not words_match_text(words, text):
        failures.append("words_text_mismatch")
    return failures, signals, words


def _chunk_span(segment: dict[str, Any], sample_rate: int) -> tuple[int, int]:
    start = max(0, round(float(segment["start"]) * sample_rate))
    return start, max(start, round(float(segment["end"]) * sample_rate))


def _chunk_index_at(spans: list[tuple[float, float]], offset: float) -> int | None:
    """Index of the chunk starting at ``offset``: a CTC fallback event carries its chunk start time."""
    for index, (start, _) in enumerate(spans):
        if abs(start - offset) <= 0.01:
            return index
    return None


def _new_record(index: int, start: float, end: float, signals: dict[str, Any], strong: list[str], auxiliary: list[str]) -> dict[str, Any]:
    return {
        "index": index,
        "start": round(start, 3),
        "end": round(end, 3),
        "duration": round(end - start, 3),
        "strong": strong,
        "auxiliary": auxiliary,
        "before": signals,
        "status": STATUS_NOT_TRIGGERED,
        "review_required": False,
        "split_at": None,
        "after": [],
        "failures": [],
        "merged": None,
        "error": None,
        "rerun_seconds": 0.0,
    }


def _empty_half(offset: float, failures: list[str]) -> dict[str, Any]:
    """The record of a half that produced nothing usable (not run, or failed)."""
    return {
        "failures": failures,
        "signals": None,
        "seconds": 0.0,
        "words": 0,
        "ctc_fallbacks": 0,
        "error": None,
        "_offset": offset,
        "_text": "",
        "_words": [],
        "_fallbacks": [],
    }


def _merge_halves(halves: list[dict[str, Any]], separator: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Join two validated halves: text with the chunk separator, words with the global offset added once."""
    words: list[dict[str, Any]] = []
    fallbacks: list[dict[str, Any]] = []
    for half in halves:
        offset = half["_offset"]
        words.extend(
            {
                "word": word["text"],
                "text": word["text"],
                "start": round(word["start"] + offset, 3),
                "end": round(word["end"] + offset, 3),
            }
            for word in half["_words"]
        )
        fallbacks.extend(
            dict(event, offset=round(float(event.get("offset", 0.0)) + offset, 3), generation_rerun=True)
            for event in half["_fallbacks"]
        )
    return separator.join(half["_text"] for half in halves), words, fallbacks


def merged_window_failures(
    text: str,
    words: list[dict[str, Any]],
    *,
    window_start: float,
    window_end: float,
    thresholds: GuardThresholds,
    ctc_fallback: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Checks on the joined window: it must be free of strong repetition and keep legal, ordered timestamps.

    The signals are classified as for a chunk, with the CTC fallback taken from the events the halves
    actually produced, so a joined window with two auxiliary signals is rejected like a chunk would be.

    Merged word times are rounded to the millisecond, so a time on a window border may round outwards
    by half a millisecond. That much is still inside the window; anything further is not.
    """
    failures: list[str] = []
    signals = chunk_signals(text, window_end - window_start, ctc_fallback=bool(ctc_fallback))
    strong, auxiliary = classify_signals(signals, thresholds)
    if strong:
        failures.append("merged_still_repeating")
    if len(auxiliary) >= 2:
        failures.append("merged_still_suspect")
    slack = TIME_RESOLUTION_SECONDS / 2 + 1e-9
    previous_start = window_start
    for word in words:
        start, end = float(word["start"]), float(word["end"])
        if not (window_start - slack <= start <= end <= window_end + slack):
            failures.append("merged_timestamps_invalid")
            break
        if start < previous_start - 1e-6:
            failures.append("merged_timestamps_unordered")
            break
        previous_start = start
    return failures, signals


def guard_cohere_output(
    asr: Any,
    *,
    samples: Any,
    sample_rate: int,
    language: str,
    thresholds: GuardThresholds,
    transcribe: Callable[[Any], SegmentRun],
    telemetry: list[ChunkTelemetry] | None = None,
    clock: Callable[[], float] = perf_counter,
) -> GuardOutcome:
    """Re-run suspicious chunks of one finished ``generate`` result and splice validated halves back in.

    ``samples`` is the exact waveform ``generate`` consumed and ``transcribe`` runs the same model over
    a slice of it. Every window gets at most one round of two sub-inferences; the halves never overlap
    and together cover the window. A window is replaced only when both halves pass every check, the
    joined result passes them again and the window stayed within its time budget; otherwise the original
    chunk is kept and flagged for review.
    """
    thresholds = thresholds.validated()
    segments = [dict(segment) for segment in asr.segments]
    total_samples = int(np.shape(samples)[0])
    reference_rms = _rms(samples[::16]) if total_samples else 0.0
    if language in ("ja", "zh"):
        separator = ""
    elif language in (None, "auto"):
        separator = infer_separator(str(asr.text), segments)
    else:
        separator = " "

    base_fallbacks = get_alignment_fallbacks()
    spans = [(start / sample_rate, end / sample_rate) for start, end in (_chunk_span(segment, sample_rate) for segment in segments)]
    records: list[dict[str, Any]] = []
    triggered: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        start, end = spans[index]
        chunk_telemetry = telemetry[index] if telemetry is not None and index < len(telemetry) else None
        ctc_fallback = any(_chunk_index_at(spans, float(event.get("offset", 0.0))) == index for event in base_fallbacks)
        signals = chunk_signals(segment.get("text", ""), end - start, chunk_telemetry, ctc_fallback=ctc_fallback)
        strong, auxiliary = classify_signals(signals, thresholds)
        record = _new_record(index, start, end, signals, strong, auxiliary)
        if strong or auxiliary:
            record["status"] = STATUS_CANDIDATE_ONLY
        if should_rerun(strong, auxiliary):
            triggered.append(record)
        records.append(record)

    # The ratio is relative to the whole recording, but never smaller than one full-length chunk,
    # so a short file still gets its single degenerate chunk re-run. A ratio of 0 disables re-runs.
    budget_seconds = max(thresholds.max_rerun_ratio * (total_samples / sample_rate), MAX_CHUNK_SECONDS) if thresholds.max_rerun_ratio > 0 else 0.0
    scheduled: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    used_seconds = 0.0
    for record in triggered:
        if len(scheduled) >= thresholds.max_rerun_windows:
            record["status"], record["review_required"] = STATUS_BUDGET_WINDOWS, True
            skipped.append(record)
        elif used_seconds + record["duration"] > budget_seconds + 1e-9:
            record["status"], record["review_required"] = STATUS_BUDGET_RATIO, True
            skipped.append(record)
        else:
            scheduled.append(record)
            used_seconds += record["duration"]

    adopted_seconds = discarded_seconds = 0.0
    executed = adopted_count = 0
    adopted_indexes: set[int] = set()
    rerun_fallbacks: list[dict[str, Any]] = []

    window_started = 0.0

    def _run_halves(record: dict[str, Any], start_sample: int, mid: int, end_sample: int) -> list[dict[str, Any]]:
        """Run both halves of one window against one window-wide time budget (``window_started``)."""
        nonlocal window_started
        window_started = clock()
        halves: list[dict[str, Any]] = []
        timed_out = False
        for half_start, half_end in ((start_sample, mid), (mid, end_sample)):
            half_offset = half_start / sample_rate
            if timed_out or clock() - window_started > thresholds.rerun_timeout_seconds:
                timed_out = True
                halves.append(_empty_half(half_offset, ["timeout"]))
                continue
            reset_alignment_fallbacks()
            half_started = clock()
            half = _empty_half(half_offset, [])
            try:
                run = transcribe(samples[half_start:half_end])
            except Exception as exc:
                run = None
                half["failures"], half["error"] = ["inference_error"], type(exc).__name__
            half["seconds"] = round(clock() - half_started, 4)
            record["rerun_seconds"] += half["seconds"]  # accounted before validation, so a defect there keeps the cost
            if run is not None:
                # A surprise in the validation itself is not an inference error: it reaches the
                # window-level safety net below and is reported as ``guard_error``.
                fallbacks = get_alignment_fallbacks()
                failures, signals, words = half_failures(
                    run.result,
                    duration_seconds=(half_end - half_start) / sample_rate,
                    thresholds=thresholds,
                    telemetry=run.telemetry[0] if run.telemetry else None,
                    ctc_fallback=bool(fallbacks),
                    silent=is_silent(samples[half_start:half_end], reference_rms),
                )
                half.update(
                    {
                        "failures": failures,
                        "signals": signals,
                        "words": len(words),
                        "ctc_fallbacks": len(fallbacks),
                        "_text": str(getattr(run.result, "text", "") or ""),
                        "_words": words,
                        "_fallbacks": fallbacks,
                    }
                )
            elif not half["failures"]:
                half["failures"] = ["missing_result"]  # the callback returned nothing and raised nothing
            # The timeout is per window: every half is judged against the same window start.
            if clock() - window_started > thresholds.rerun_timeout_seconds:
                timed_out = True
                half["failures"].append("timeout")
            halves.append(half)
        record["rerun_seconds"] = round(record["rerun_seconds"], 4)
        return halves

    for record in scheduled:
        index = record["index"]
        start_sample, end_sample = _chunk_span(segments[index], sample_rate)
        mid = start_sample + (end_sample - start_sample) // 2
        record["split_at"] = round(mid / sample_rate, 3)
        if end_sample - start_sample < 2:
            record["status"], record["review_required"] = STATUS_REVERTED, True
            record["failures"] = ["unsplittable_window"]
            record["after"] = [{"failures": ["unsplittable_window"]}] * 2
            continue
        executed += 1
        try:
            halves = _run_halves(record, start_sample, mid, end_sample)
            half_failures_all = sorted({name for half in halves for name in half["failures"]})
            join_failures: list[str] = []
            merged_signals: dict[str, Any] | None = None
            merged = None
            if not half_failures_all:
                merged_text, merged_words, merged_fallbacks = _merge_halves(halves, separator)
                join_failures, merged_signals = merged_window_failures(
                    merged_text,
                    merged_words,
                    window_start=start_sample / sample_rate,
                    window_end=end_sample / sample_rate,
                    thresholds=thresholds,
                    ctc_fallback=bool(merged_fallbacks),  # the CTC events the halves actually produced
                )
                merged = (merged_text, merged_words, merged_fallbacks)
                # Time spent validating and splicing counts against the same window budget.
                if clock() - window_started > thresholds.rerun_timeout_seconds:
                    join_failures.append("timeout")
            record["failures"] = sorted(set(half_failures_all + join_failures))
            record["merged"] = {"failures": join_failures, "signals": merged_signals}
        except Exception as exc:  # last resort: a defect in the guard must never cost the original chunk
            set_alignment_fallbacks(base_fallbacks)
            record["status"], record["review_required"] = STATUS_REVERTED, True
            record["failures"], record["error"] = ["guard_error"], type(exc).__name__
            record["after"] = []
            discarded_seconds += record["rerun_seconds"]
            continue
        record["after"] = [{key: value for key, value in half.items() if not key.startswith("_")} for half in halves]
        if not record["failures"] and merged is not None:
            merged_text, merged_words, merged_fallbacks = merged
            segments[index] = {
                "start": segments[index]["start"],
                "end": segments[index]["end"],
                "text": merged_text,
                "words": merged_words,
            }
            adopted_indexes.add(index)
            adopted_count += 1
            adopted_seconds += record["rerun_seconds"]
            rerun_fallbacks.extend(merged_fallbacks)
            record["status"] = STATUS_ADOPTED
        else:
            discarded_seconds += record["rerun_seconds"]
            record["status"], record["review_required"] = STATUS_REVERTED, True

    # The replaced chunks no longer exist, so their CTC fallback events go with them.
    kept_fallbacks = [event for event in base_fallbacks if _chunk_index_at(spans, float(event.get("offset", 0.0))) not in adopted_indexes]
    final_fallbacks = sorted(
        kept_fallbacks + rerun_fallbacks,
        key=lambda event: float(event.get("offset", 0.0)),
    )
    set_alignment_fallbacks(final_fallbacks)

    rerun_seconds = round(adopted_seconds + discarded_seconds, 4)
    report = {
        "enabled": True,
        "thresholds": thresholds.as_report(),
        "token_telemetry": "unknown" if telemetry is None else "observed",
        "chunks": {
            "count": len(records),
            "token_budget_reached": sum(1 for record in records if record["before"]["token_budget_reached"] is True),
            "ctc_fallbacks": sum(1 for record in records if record["before"]["ctc_fallback"]),
        },
        "signal_max": {
            key: max((record["before"][key] for record in records if record["before"][key] is not None), default=None)
            for key in ("same_char_run", "phrase_repeat", "chars_per_second")
        },
        # Per chunk: same-char run, phrase repeat, chars/s, generated tokens (-1 unknown),
        # budget reached (-1 unknown) and CTC fallback. Aggregate numbers only, for calibration.
        "chunk_signals": [
            [
                record["before"]["same_char_run"],
                record["before"]["phrase_repeat"],
                record["before"]["chars_per_second"],
                -1 if record["before"]["generated_tokens"] is None else record["before"]["generated_tokens"],
                -1 if record["before"]["token_budget_reached"] is None else int(record["before"]["token_budget_reached"]),
                int(record["before"]["ctc_fallback"]),
            ]
            for record in records
        ],
        "counts": {
            "candidates": sum(1 for record in records if record["status"] != STATUS_NOT_TRIGGERED),
            "triggered": len(triggered),
            "rerun": executed,
            "adopted": adopted_count,
            "reverted": sum(1 for record in scheduled if record["status"] == STATUS_REVERTED),
            "budget_skipped": len(skipped),
            "needs_review": sum(1 for record in records if record["review_required"]),
        },
        "seconds": {
            "rerun_adopted": round(adopted_seconds, 4),
            "rerun_discarded": round(discarded_seconds, 4),
            "rerun_total": rerun_seconds,
        },
        "windows": [record for record in records if record["status"] != STATUS_NOT_TRIGGERED],
    }
    text = separator.join(str(segment.get("text", "")) for segment in segments)
    return GuardOutcome(
        segments=segments,
        text=text,
        rerun_seconds=rerun_seconds,
        alignment_fallbacks=final_fallbacks,
        report=report,
    )
