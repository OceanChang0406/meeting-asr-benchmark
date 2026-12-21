"""Synthetic, offline tests for the MLX and CUDA Cohere repetition guard.

Every transcript below is made up for the test: no real recognition output is used as a fixture.
"""

import contextlib
import io
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import src.asr.cohere_patch as cohere_patch
from scripts.benchmark import cohere_guard_effective_config, parse_args, resolve_cohere_guard
from src.asr.cohere_guard import (
    DEFAULT_MAX_RERUN_RATIO,
    STATUS_ADOPTED,
    STATUS_BUDGET_RATIO,
    STATUS_BUDGET_WINDOWS,
    STATUS_CANDIDATE_ONLY,
    STATUS_NOT_TRIGGERED,
    STATUS_REVERTED,
    ChunkTelemetry,
    DecodeObserver,
    GuardThresholds,
    SegmentRun,
    chunk_signals,
    classify_signals,
    cohere_chunk_boundaries,
    guard_cohere_output,
    infer_separator,
    is_silent,
    longest_phrase_repeat,
    longest_same_char_run,
    merged_window_failures,
    should_rerun,
    signal_text,
)
from src.asr.cohere_mlx import transcribe_cohere_mlx

SR = 16000
LOOP = "安" * 40
CLEAN = "子丑寅卯"
FAST = "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽"  # 32 distinct characters
EMPTY_COUNTS = {"candidates": 0, "triggered": 0, "rerun": 0, "adopted": 0, "reverted": 0, "budget_skipped": 0, "needs_review": 0}


def make_asr(chunks, text=None):
    """STTOutput-like object built from (start, end, text) chunks."""
    return SimpleNamespace(
        text="".join(chunk[2] for chunk in chunks) if text is None else text,
        segments=[{"start": start, "end": end, "text": body} for start, end, body in chunks],
    )


def make_run(body, seconds=0.5, *, tokens=None, words=None, duration=None, fallbacks=None):
    """One fake sub-inference whose word timestamps are local to the re-run half."""
    if words is None:
        words = [{"word": char, "text": char, "start": 0.2 * index, "end": 0.2 * index + 0.15} for index, char in enumerate(body)]
    duration = max((word["end"] for word in words), default=0.0) if duration is None else duration
    result = SimpleNamespace(text=body, segments=[{"start": 0.0, "end": duration, "text": body, "words": words}])
    telemetry = None if tokens is None else [ChunkTelemetry(generated_tokens=tokens, token_budget_reached=False)]
    return SegmentRun(result, seconds, telemetry), fallbacks


def compact_run(body, seconds=0.5, **kwargs):
    """Like ``make_run`` with word timestamps packed into the first 0.8 s (for one-second halves)."""
    step = min(0.2, 0.8 / max(len(body), 1))
    words = [{"word": char, "text": char, "start": round(step * index, 4), "end": round(step * index + step * 0.6, 4)} for index, char in enumerate(body)]
    return make_run(body, seconds, words=words, **kwargs)


def scripted(runs, now):
    """A ``transcribe`` callback that replays ``runs`` in order, advances the fake clock and records its slices."""
    calls = []
    queue = list(runs)

    def transcribe(slice_):
        calls.append(slice_)
        item = queue.pop(0)
        if isinstance(item, Exception):
            now[0] += 0.3
            raise item
        run, fallbacks = item
        if fallbacks:
            cohere_patch.set_alignment_fallbacks(fallbacks)
        now[0] += run.seconds
        return run

    transcribe.calls = calls
    return transcribe


def ramp(seconds):
    """A non-silent, position-coded waveform so every re-run slice can be checked sample by sample."""
    return (np.arange(int(round(seconds * SR))) % 1000) / 2000.0 + 0.05


class TestSignals(unittest.TestCase):
    def test_same_char_and_phrase_runs(self):
        self.assertEqual(longest_same_char_run(""), 0)
        self.assertEqual(longest_same_char_run(signal_text("好，好、好！好？")), 4)
        self.assertEqual(longest_phrase_repeat(""), (0, 0))
        self.assertEqual(longest_phrase_repeat("甲"), (1, 0))
        self.assertEqual(longest_phrase_repeat("非常非常重要"), (2, 2))
        self.assertEqual(longest_phrase_repeat("甲乙" * 7), (7, 2))
        self.assertEqual(longest_phrase_repeat("一二三" * 5), (5, 3))
        self.assertEqual(longest_phrase_repeat("ABCABCABCABCABCAB"), (5, 3))
        self.assertEqual(longest_phrase_repeat("abababa"), (3, 2))  # counted without overlap
        self.assertEqual(longest_phrase_repeat(signal_text("ＡＢab" * 4)), (8, 2))  # NFKC and case folding first

    def test_phrase_repeat_considers_every_start_and_matches_a_brute_force_reference(self):
        # R2-01: a hit on one repetition must not skip the start positions that lie inside it.
        def brute_force(text):
            best = (1 if text else 0, 0)
            for length in range(2, 9):
                for start in range(len(text) - 2 * length + 1):
                    count = 1
                    while text[start + count * length : start + (count + 1) * length] == text[start : start + length]:
                        count += 1
                    if count > best[0]:
                        best = (count, length)
            return best

        self.assertEqual(longest_phrase_repeat("甲乙" * 5), (5, 2))
        self.assertEqual(longest_phrase_repeat("甲甲甲" + "甲乙" * 4), (4, 2))  # one below the threshold
        self.assertEqual(longest_phrase_repeat("甲甲甲" + "甲乙" * 5), (5, 2))
        self.assertEqual(longest_phrase_repeat("甲甲甲" + "甲乙" * 42), (42, 2))
        self.assertEqual(longest_phrase_repeat("甲甲甲" + "甲乙" * 20_000), (20_000, 2))  # long input stays linear
        for alphabet, size in (("ab", 10), ("abc", 7), ("甲乙丙丁", 5)):
            for length in range(size + 1):
                for indexes in itertools.product(range(len(alphabet)), repeat=length):
                    text = "".join(alphabet[index] for index in indexes)
                    self.assertEqual(longest_phrase_repeat(text), brute_force(text), msg=text)

    def test_normal_repetition_numbers_stutter_and_emphasis_stay_below_thresholds(self):
        for text in (
            "二零二五年",  # a year
            "一三八零零一三八零零零",  # a phone number
            "三百二十五點五趴",
            "編號九五二七九五二七",
            "我我我我我我覺得",  # stutter
            "非常非常非常非常重要",  # emphasis
            "對對對對對",
            "哈哈哈哈哈哈哈",
            "the the the",
            "very very very very good",
        ):
            signals = chunk_signals(text, 10.0, ChunkTelemetry(generated_tokens=30, token_budget_reached=False))
            strong, auxiliary = classify_signals(signals, GuardThresholds())
            self.assertEqual(strong, [], msg=text)
            self.assertEqual(auxiliary, [], msg=text)
            self.assertFalse(should_rerun(strong, auxiliary), msg=text)

    def test_thresholds_are_inclusive_lower_bounds(self):
        def classify(**overrides):
            base = {"chars": 20, "same_char_run": 0, "phrase_repeat": 1, "phrase_len": 0, "chars_per_second": 5.0, "generated_tokens": 20, "token_budget_reached": False, "ctc_fallback": False}
            return classify_signals({**base, **overrides}, GuardThresholds())

        self.assertEqual(classify(same_char_run=9), ([], []))
        self.assertEqual(classify(same_char_run=10), (["same_char_run"], []))
        self.assertEqual(classify(phrase_repeat=4), ([], []))
        self.assertEqual(classify(phrase_repeat=5), (["phrase_repeat"], []))
        self.assertEqual(classify(chars_per_second=12.0), ([], []))
        self.assertEqual(classify(chars_per_second=12.01), ([], ["chars_per_second"]))
        self.assertEqual(classify(ctc_fallback=True), ([], ["ctc_capacity"]))
        self.assertEqual(classify(token_budget_reached=True), (["token_budget"], []))
        self.assertEqual(classify(token_budget_reached=None), ([], []))

    def test_auxiliary_signals_need_company_and_a_budget_counts_as_strong(self):
        self.assertFalse(should_rerun([], ["ctc_capacity"]))
        self.assertFalse(should_rerun([], ["chars_per_second"]))
        self.assertTrue(should_rerun([], ["ctc_capacity", "chars_per_second"]))
        self.assertTrue(should_rerun(["token_budget"], []))

    def test_unobservable_telemetry_is_unknown_not_guessed(self):
        signals = chunk_signals("一二三", 1.0, None)
        self.assertIsNone(signals["generated_tokens"])
        self.assertIsNone(signals["token_budget_reached"])
        observed = chunk_signals("一二三", 0.5, ChunkTelemetry(generated_tokens=3, token_budget_reached=False))
        self.assertEqual(observed["generated_tokens"], 3)
        self.assertEqual(observed["chars_per_second"], 6.0)
        self.assertIsNone(chunk_signals("", 0.0)["chars_per_second"])

    def test_multilingual_signal_text_ignores_punctuation_and_symbols(self):
        self.assertEqual(signal_text("Hello, Wiegand-26！ 你好，世界。"), "hellowiegand26你好世界")
        self.assertEqual(signal_text("３．１４ ＡＢＣ ｶﾞ"), "314abcガ")


class TestGuardThresholds(unittest.TestCase):
    def test_rejects_unusable_values(self):
        for bad in (
            GuardThresholds(max_same_char_run=1),
            GuardThresholds(max_phrase_repeat=0),
            GuardThresholds(max_chars_per_second=0),
            GuardThresholds(max_chars_per_second=float("nan")),
            GuardThresholds(max_rerun_windows=-1),
            GuardThresholds(max_rerun_ratio=1.5),
            GuardThresholds(max_rerun_ratio=float("inf")),
            GuardThresholds(rerun_timeout_seconds=0),
        ):
            with self.subTest(thresholds=bad), self.assertRaises(ValueError):
                bad.validated()
        self.assertEqual(GuardThresholds(max_rerun_ratio=0).validated(), GuardThresholds(max_rerun_ratio=0))
        self.assertEqual(GuardThresholds().as_report()["max_phrase_repeat"], 5)


class TestDecodeObserver(unittest.TestCase):
    def test_instance_decode_restored_on_exception(self):
        model = self._Model([], [])
        original = model.decode
        model.decode = original
        with self.assertRaises(RuntimeError), DecodeObserver(model):
            raise RuntimeError("interrupted")
        self.assertIs(model.decode, original)

    class _Model:
        def __init__(self, steps, chunk_sizes):
            self.config = SimpleNamespace(eos_token_id=3)
            self.steps = list(steps)
            self.chunk_sizes = chunk_sizes

        def decode(self, ids, memory, valid, cache):
            return self.steps.pop(0)

        def emulate_generate(self):
            for size in self.chunk_sizes:
                cache = object()  # generate builds a fresh KV cache for every chunk
                for _ in range(size):
                    self.decode(None, None, None, cache)

    def test_counts_tokens_per_chunk_and_detects_exhausted_budget(self):
        # chunk 1: 4 tokens then EOS; chunk 2: 6 tokens without EOS (budget exhausted); chunk 3: EOS at once
        model = self._Model([7, 8, 9, 7, 3, 5, 5, 5, 5, 5, 5, 3], [5, 6, 1])
        with DecodeObserver(model, last_token=lambda logits: logits) as observer:
            model.emulate_generate()
            self.assertFalse(observer.failed)
            telemetry = observer.telemetry(3)
        self.assertEqual(telemetry, [ChunkTelemetry(4, False), ChunkTelemetry(6, True), ChunkTelemetry(0, False)])
        self.assertNotIn("decode", vars(model), "the class method must be visible again")

    def test_reports_unknown_whenever_nothing_reliable_was_observed(self):
        model = self._Model([7, 8], [2])
        with DecodeObserver(model, last_token=lambda logits: logits) as observer:
            model.emulate_generate()
            self.assertIsNone(observer.telemetry(3), "a chunk count mismatch means the grouping cannot be trusted")

        def broken(logits):
            raise RuntimeError("no logits")

        model = self._Model([7, 8], [2])
        with DecodeObserver(model, last_token=broken) as observer:
            model.emulate_generate()
            self.assertTrue(observer.failed)
            self.assertIsNone(observer.telemetry(1))

        model = self._Model([7, 3], [2])
        model.config = SimpleNamespace()  # no EOS id: "no EOS seen" would be a guess
        with DecodeObserver(model, last_token=lambda logits: logits) as observer:
            model.emulate_generate()
            self.assertTrue(observer.failed)
            self.assertIsNone(observer.telemetry(1))

        observer = DecodeObserver(object(), last_token=lambda logits: logits).__enter__()
        self.assertTrue(observer.failed, "a model without decode cannot be observed")
        self.assertIsNone(observer.telemetry(0))


class TestGuardCohereOutput(unittest.TestCase):
    def setUp(self):
        cohere_patch.reset_alignment_fallbacks()
        self.addCleanup(cohere_patch.reset_alignment_fallbacks)
        self.now = [0.0]

    def clock(self):
        return self.now[0]

    def guard(self, asr, samples, runs, **overrides):
        self.transcribe = scripted(runs, self.now)
        options = {
            "samples": samples,
            "sample_rate": SR,
            "language": "zh",
            "thresholds": GuardThresholds(),
            "transcribe": self.transcribe,
            "clock": self.clock,
        }
        options.update(overrides)
        return guard_cohere_output(asr, **options)

    def test_adopts_clean_halves_and_applies_the_global_offset_once(self):
        samples = ramp(100.0)
        asr = make_asr([(0.0, 30.0, "甲乙丙丁"), (30.0, 60.0, LOOP), (60.0, 100.0, "戊己庚辛")])
        cohere_patch.set_alignment_fallbacks(
            [
                {"offset": 0.0, "chunk_seconds": 30.0, "reason": "kept", "text_chars": 4},
                {"offset": 30.0, "chunk_seconds": 30.0, "reason": "replaced chunk", "text_chars": 40},
            ]
        )
        outcome = self.guard(
            asr,
            samples,
            [
                make_run(CLEAN, 0.7, tokens=10, duration=15.8, fallbacks=[{"offset": 0.0, "chunk_seconds": 15.85, "reason": "rerun half", "text_chars": 4}]),
                make_run("辰巳午未", 0.6, tokens=9, duration=15.7),
            ],
            telemetry=[ChunkTelemetry(6, False), ChunkTelemetry(1024, True), ChunkTelemetry(6, False)],
        )
        transcribe = self.transcribe
        # The two slices tile [30 s, 60 s) exactly: sample-exact, no gap, no overlap.
        self.assertEqual(len(transcribe.calls), 2)
        self.assertTrue(np.array_equal(transcribe.calls[0], samples[30 * SR : 45 * SR]))
        self.assertTrue(np.array_equal(transcribe.calls[1], samples[45 * SR : 60 * SR]))

        self.assertEqual([segment["text"] for segment in outcome.segments], ["甲乙丙丁", "子丑寅卯辰巳午未", "戊己庚辛"])
        self.assertEqual(outcome.text, "甲乙丙丁子丑寅卯辰巳午未戊己庚辛")
        self.assertEqual(asr.segments[1]["text"], LOOP, "the finished generate result is never mutated")
        words = outcome.segments[1]["words"]
        self.assertEqual([word["text"] for word in words], list("子丑寅卯辰巳午未"))
        self.assertEqual([(word["start"], word["end"]) for word in words[:1]], [(30.0, 30.15)])
        self.assertEqual([(word["start"], word["end"]) for word in words[4:5]], [(45.0, 45.15)])
        self.assertEqual([(segment["start"], segment["end"]) for segment in outcome.segments], [(0.0, 30.0), (30.0, 60.0), (60.0, 100.0)])

        report = outcome.report
        self.assertEqual(report["token_telemetry"], "observed")
        self.assertEqual(report["chunks"], {"count": 3, "token_budget_reached": 1, "ctc_fallbacks": 2})
        self.assertEqual(report["signal_max"], {"same_char_run": 40, "phrase_repeat": 20, "chars_per_second": 1.3333})
        self.assertEqual(report["chunk_signals"], [[1, 1, 0.1333, 6, 0, 1], [40, 20, 1.3333, 1024, 1, 1], [1, 1, 0.1, 6, 0, 0]])
        self.assertEqual(report["counts"], {"candidates": 2, "triggered": 1, "rerun": 1, "adopted": 1, "reverted": 0, "budget_skipped": 0, "needs_review": 0})
        self.assertEqual(report["seconds"], {"rerun_adopted": 1.3, "rerun_discarded": 0.0, "rerun_total": 1.3})
        self.assertAlmostEqual(outcome.rerun_seconds, 1.3)
        self.assertEqual((report["windows"][0]["index"], report["windows"][0]["status"]), (0, STATUS_CANDIDATE_ONLY))  # CTC only, never re-run
        window = report["windows"][1]
        self.assertEqual((window["index"], window["start"], window["end"], window["split_at"], window["status"]), (1, 30.0, 60.0, 45.0, STATUS_ADOPTED))
        self.assertEqual(window["strong"], ["same_char_run", "phrase_repeat", "token_budget"])
        self.assertEqual(window["auxiliary"], ["ctc_capacity"])
        self.assertFalse(window["review_required"])
        self.assertEqual([half["failures"] for half in window["after"]], [[], []])
        self.assertEqual([(half["seconds"], half["words"], half["ctc_fallbacks"]) for half in window["after"]], [(0.7, 4, 1), (0.6, 4, 0)])

        # CTC fallbacks of the replaced chunk are dropped; re-run ones are kept with the global offset.
        self.assertEqual(
            outcome.alignment_fallbacks,
            [
                {"offset": 0.0, "chunk_seconds": 30.0, "reason": "kept", "text_chars": 4},
                {"offset": 30.0, "chunk_seconds": 15.85, "reason": "rerun half", "text_chars": 4, "generation_rerun": True},
            ],
        )
        self.assertEqual(cohere_patch.get_alignment_fallbacks(), outcome.alignment_fallbacks)
        serialized = json.dumps(report, ensure_ascii=False)
        self.assertNotIn(LOOP, serialized)  # reports carry counts and time ranges, never transcript text
        self.assertNotIn(CLEAN, serialized)

    def test_two_auxiliary_signals_trigger_and_a_short_file_still_gets_its_window(self):
        samples = ramp(2.0)
        asr = make_asr([(0.0, 2.0, FAST)])  # 32 distinct chars in 2 s: 16 chars/s, no repetition
        cohere_patch.set_alignment_fallbacks([{"offset": 0.0, "chunk_seconds": 2.0, "reason": "ctc", "text_chars": len(FAST)}])
        outcome = self.guard(asr, samples, [make_run("子丑", 0.2, duration=0.9), make_run("寅卯", 0.2, duration=0.9)], telemetry=[ChunkTelemetry(40, False)])
        window = outcome.report["windows"][0]
        self.assertEqual((window["strong"], window["auxiliary"]), ([], ["chars_per_second", "ctc_capacity"]))
        self.assertEqual(window["status"], STATUS_ADOPTED)
        self.assertEqual(outcome.text, "子丑寅卯")
        self.assertEqual(outcome.report["counts"]["adopted"], 1)

    def test_keeps_original_when_either_half_fails(self):
        samples = ramp(60.0)
        asr = make_asr([(0.0, 30.0, "甲乙丙丁"), (30.0, 60.0, LOOP)])
        first = make_run(CLEAN)
        cases = {
            "still_repeating": make_run("寅" * 12),
            "missing_segment": make_run("", words=[]),
            "missing_words": make_run("辰巳午未", words=[]),
            "invalid_timestamps": make_run("辰巳午未", words=[{"word": "辰", "text": "辰", "start": float("nan"), "end": 1.0}]),
            "end_before_start": make_run("辰巳午未", words=[{"word": "辰", "text": "辰", "start": 2.0, "end": 1.0}]),
            "outside_half": make_run("辰巳午未", words=[{"word": "辰", "text": "辰", "start": 0.0, "end": 15.85 + 0.5}]),
            "unordered_timestamps": make_run(
                "辰巳午未", words=[{"word": "辰", "text": "辰", "start": 2.0, "end": 2.2}, {"word": "巳", "text": "巳", "start": 1.0, "end": 1.2}]
            ),
            "inference_error": RuntimeError("boom"),
        }
        expected_failures = {
            "end_before_start": "invalid_timestamps",
            "outside_half": "invalid_timestamps",
        }
        for label, second in cases.items():
            expected = expected_failures.get(label, label)
            with self.subTest(failure=label):
                outcome = self.guard(asr, samples, [first, second])
                self.assertEqual([segment["text"] for segment in outcome.segments], ["甲乙丙丁", LOOP])
                self.assertEqual(outcome.text, asr.text)
                self.assertEqual((outcome.alignment_fallbacks, cohere_patch.get_alignment_fallbacks()), ([], []))
                window = outcome.report["windows"][0]
                self.assertEqual(window["status"], STATUS_REVERTED)
                self.assertTrue(window["review_required"])
                self.assertIn(expected, window["after"][1]["failures"])
                self.assertEqual(outcome.report["counts"]["needs_review"], 1)
                self.assertNotIn("boom", json.dumps(outcome.report))  # exception messages never reach the report
        outcome = self.guard(asr, samples, [first, cases["inference_error"]])
        self.assertEqual(outcome.report["windows"][0]["after"][1]["error"], "RuntimeError")
        self.assertEqual(outcome.report["seconds"], {"rerun_adopted": 0.0, "rerun_discarded": 0.8, "rerun_total": 0.8})

    def test_empty_half_is_fine_when_the_audio_is_silent(self):
        samples = np.zeros(60 * SR, dtype=np.float32)
        samples[30 * SR : 45 * SR] = 0.2
        asr = make_asr([(0.0, 30.0, "甲乙丙丁"), (30.0, 60.0, LOOP)])
        outcome = self.guard(asr, samples, [make_run(CLEAN), make_run("", words=[])])
        self.assertEqual(outcome.segments[1]["text"], CLEAN)
        self.assertEqual(outcome.report["counts"]["adopted"], 1)
        self.assertTrue(is_silent(np.zeros(SR, dtype=np.float32), 0.2))
        self.assertFalse(is_silent(np.full(SR, 0.2, dtype=np.float32), 0.2))

    def test_timeout_skips_the_remaining_half(self):
        asr = make_asr([(0.0, 30.0, LOOP)])
        outcome = self.guard(asr, ramp(30.0), [make_run(CLEAN, seconds=90.0)], thresholds=GuardThresholds(rerun_timeout_seconds=60.0))
        self.assertEqual(len(self.transcribe.calls), 1, "the second sub-inference must not start after the timeout")
        window = outcome.report["windows"][0]
        self.assertEqual([half["failures"] for half in window["after"]], [["timeout"], ["timeout"]])
        self.assertEqual((window["status"], outcome.segments[0]["text"]), (STATUS_REVERTED, LOOP))
        self.assertEqual(outcome.report["seconds"]["rerun_discarded"], 90.0)

    def test_budget_skips_beyond_the_limits_and_flags_them_for_review(self):
        samples = ramp(180.0)
        asr = make_asr([(0.0, 30.0, "甲"), (30.0, 60.0, LOOP), (60.0, 90.0, "乙"), (90.0, 120.0, LOOP), (120.0, 180.0, "丙")])
        runs = lambda: [make_run(CLEAN), make_run("辰巳午未")] * 2  # noqa: E731
        statuses = lambda outcome: [window["status"] for window in outcome.report["windows"]]  # noqa: E731

        outcome = self.guard(asr, samples, runs(), thresholds=GuardThresholds(max_rerun_windows=1))
        self.assertEqual(statuses(outcome), [STATUS_ADOPTED, STATUS_BUDGET_WINDOWS])
        self.assertEqual(len(self.transcribe.calls), 2, "a skipped window costs no inference")
        self.assertEqual(outcome.segments[3]["text"], LOOP)
        self.assertEqual(outcome.report["counts"], {"candidates": 2, "triggered": 2, "rerun": 1, "adopted": 1, "reverted": 0, "budget_skipped": 1, "needs_review": 1})

        outcome = self.guard(asr, samples, runs(), thresholds=GuardThresholds(max_rerun_ratio=0.2))
        self.assertEqual(statuses(outcome), [STATUS_ADOPTED, STATUS_BUDGET_RATIO])  # a second 30 s window would exceed 20% of 180 s
        self.assertEqual(len(self.transcribe.calls), 2)

        outcome = self.guard(asr, samples, runs(), thresholds=GuardThresholds(max_rerun_ratio=0.5))
        self.assertEqual(statuses(outcome), [STATUS_ADOPTED, STATUS_ADOPTED])
        self.assertEqual(outcome.text, "甲子丑寅卯辰巳午未乙子丑寅卯辰巳午未丙")

        outcome = self.guard(asr, samples, runs(), thresholds=GuardThresholds(max_rerun_ratio=0))
        self.assertEqual(statuses(outcome), [STATUS_BUDGET_RATIO, STATUS_BUDGET_RATIO])
        self.assertEqual(self.transcribe.calls, [])

        outcome = self.guard(asr, samples, runs(), thresholds=GuardThresholds(max_rerun_windows=0))
        self.assertEqual(statuses(outcome), [STATUS_BUDGET_WINDOWS, STATUS_BUDGET_WINDOWS])
        self.assertEqual(outcome.report["counts"]["needs_review"], 2)

    def test_head_tail_and_adjacent_windows_tile_their_chunks(self):
        samples = np.concatenate([ramp(91.0), ramp(0.001)[:1]])  # the last chunk has an odd number of samples
        asr = make_asr([(0.0, 30.0, LOOP), (30.0, 60.0, LOOP), (60.0, 91.0 + 1 / SR, LOOP)])
        outcome = self.guard(asr, samples, [make_run(CLEAN), make_run("辰巳午未")] * 3, thresholds=GuardThresholds(max_rerun_ratio=1.0))
        calls = self.transcribe.calls
        self.assertEqual(len(calls), 6)
        self.assertTrue(np.array_equal(calls[0], samples[0 : 15 * SR]))
        self.assertTrue(np.array_equal(calls[1], samples[15 * SR : 30 * SR]))
        self.assertTrue(np.array_equal(calls[2], samples[30 * SR : 45 * SR]))
        self.assertTrue(np.array_equal(calls[4], samples[60 * SR : 1208000]))
        self.assertTrue(np.array_equal(calls[5], samples[1208000:]))
        self.assertEqual((len(calls[4]), len(calls[5])), (248000, 248001))
        self.assertEqual([window["status"] for window in outcome.report["windows"]], [STATUS_ADOPTED] * 3)
        self.assertEqual(outcome.text, CLEAN + "辰巳午未" + CLEAN + "辰巳午未" + CLEAN + "辰巳午未")
        words = outcome.segments[2]["words"]
        self.assertEqual([(word["start"], word["end"]) for word in words[:1]], [(60.0, 60.15)])
        self.assertEqual([(word["start"], word["end"]) for word in words[4:5]], [(75.5, 75.65)])

    def test_ctc_fallback_alone_is_a_candidate_but_never_reruns(self):
        asr = make_asr([(0.0, 30.0, "甲乙丙丁戊己庚辛")])
        cohere_patch.set_alignment_fallbacks([{"offset": 0.0, "chunk_seconds": 30.0, "reason": "ctc", "text_chars": 8}])
        outcome = self.guard(asr, ramp(30.0), [], telemetry=[ChunkTelemetry(12, False)])
        self.assertEqual(self.transcribe.calls, [])
        self.assertEqual(outcome.segments, asr.segments)
        self.assertEqual(outcome.text, asr.text)
        self.assertEqual(outcome.alignment_fallbacks, cohere_patch.get_alignment_fallbacks())
        self.assertEqual(outcome.report["counts"], {**EMPTY_COUNTS, "candidates": 1})
        window = outcome.report["windows"][0]
        self.assertEqual((window["status"], window["auxiliary"], window["review_required"]), (STATUS_CANDIDATE_ONLY, ["ctc_capacity"], False))
        self.assertEqual(outcome.report["chunks"]["ctc_fallbacks"], 1)

    def test_empty_audio_and_unsplittable_window(self):
        empty = self.guard(make_asr([]), np.zeros(0, dtype=np.float32), [])
        self.assertEqual((empty.segments, empty.text, empty.rerun_seconds, empty.alignment_fallbacks), ([], "", 0.0, []))
        self.assertEqual(empty.report["chunks"], {"count": 0, "token_budget_reached": 0, "ctc_fallbacks": 0})
        self.assertEqual(empty.report["counts"], EMPTY_COUNTS)
        self.assertEqual(empty.report["windows"], [])
        self.assertEqual(empty.report["signal_max"], {"same_char_run": None, "phrase_repeat": None, "chars_per_second": None})

        outcome = self.guard(make_asr([(0.0, 1 / SR, LOOP)]), np.ones(1, dtype=np.float32), [], thresholds=GuardThresholds(max_rerun_ratio=1.0))
        self.assertEqual(self.transcribe.calls, [])
        window = outcome.report["windows"][0]
        self.assertEqual((window["status"], window["review_required"]), (STATUS_REVERTED, True))
        self.assertEqual([half["failures"] for half in window["after"]], [["unsplittable_window"]] * 2)

    def test_counts_conserve_and_unknown_telemetry_is_reported(self):
        samples = ramp(150.0)
        asr = make_asr([(0.0, 30.0, LOOP), (30.0, 60.0, LOOP), (60.0, 90.0, LOOP), (90.0, 150.0, "甲乙丙丁")])
        outcome = self.guard(
            asr,
            samples,
            [make_run(CLEAN, 0.4), make_run("寅" * 30, 0.9), make_run(CLEAN, 0.5), make_run("辰巳午未", 0.5)],
            thresholds=GuardThresholds(max_rerun_windows=2, max_rerun_ratio=1.0),
        )
        report = outcome.report
        counts = report["counts"]
        self.assertEqual(report["token_telemetry"], "unknown")
        self.assertEqual((counts["adopted"], counts["reverted"], counts["budget_skipped"], counts["needs_review"]), (1, 1, 1, 2))
        self.assertEqual(counts["triggered"], counts["adopted"] + counts["reverted"] + counts["budget_skipped"])
        self.assertEqual(counts["rerun"], counts["adopted"] + counts["reverted"])
        self.assertEqual(report["seconds"], {"rerun_adopted": 1.0, "rerun_discarded": 1.3, "rerun_total": 2.3})
        self.assertEqual(outcome.rerun_seconds, 2.3)
        self.assertEqual(report["chunks"], {"count": 4, "token_budget_reached": 0, "ctc_fallbacks": 0})
        self.assertEqual(report["chunk_signals"][0], [40, 20, 1.3333, -1, -1, 0])
        self.assertEqual([segment["text"] for segment in outcome.segments], [LOOP, CLEAN + "辰巳午未", LOOP, "甲乙丙丁"])
        self.assertEqual(len(self.transcribe.calls), 4)

    def test_patterned_text_can_trigger_but_an_unimproved_window_is_kept_and_flagged(self):
        # Known limit of text-only signals: a regularly patterned string (a code read aloud) looks like a
        # phrase loop, so it costs a re-run. Both halves decode the same pattern and the joined text trips
        # the phrase signal again: the re-run improved nothing, so the chunk is kept as it was and flagged.
        samples = ramp(30.0)
        patterned = "五五六六" * 6
        asr = make_asr([(0.0, 30.0, patterned)])
        outcome = self.guard(asr, samples, [make_run("五五六六" * 3, duration=14.0), make_run("五五六六" * 3, duration=14.0)])
        window = outcome.report["windows"][0]
        self.assertEqual(window["strong"], ["phrase_repeat"])
        self.assertEqual([half["failures"] for half in window["after"]], [[], []])
        self.assertEqual((window["status"], window["review_required"], window["failures"]), (STATUS_REVERTED, True, ["merged_still_repeating"]))
        self.assertEqual(window["merged"]["signals"]["phrase_repeat"], 6)
        self.assertEqual((outcome.text, outcome.segments[0]["text"]), (patterned, patterned))
        self.assertEqual((outcome.report["counts"]["adopted"], outcome.report["counts"]["needs_review"]), (0, 1))
        self.assertEqual(outcome.report["seconds"]["rerun_discarded"], 1.0)
        # A real loop inside one half fails the half check and keeps the original chunk.
        outcome = self.guard(asr, samples, [make_run("五五六六" * 3, duration=14.0), make_run("五五六六" * 6, duration=14.0)])
        self.assertEqual(outcome.segments[0]["text"], patterned)
        self.assertEqual(outcome.report["counts"]["needs_review"], 1)
        self.assertIn("still_repeating", outcome.report["windows"][0]["after"][1]["failures"])

    def test_chunk_separators_follow_the_language(self):
        self.assertEqual(infer_separator("ab cd", [{"text": "ab"}, {"text": "cd"}]), " ")
        self.assertEqual(infer_separator("abcd", [{"text": "ab"}, {"text": "cd"}]), "")
        self.assertEqual(infer_separator("ab", [{"text": "ab"}]), "")
        english_loop = "x " * 20
        cases = {
            "en": (make_asr([(0.0, 30.0, "ab"), (30.0, 60.0, english_loop)]), ["cd", "ef"], "ab cd ef"),
            "auto": (make_asr([(0.0, 30.0, "ab"), (30.0, 60.0, english_loop)], text="ab " + english_loop), ["cd", "ef"], "ab cd ef"),
            "zh": (make_asr([(0.0, 30.0, "甲乙"), (30.0, 60.0, LOOP)]), ["子丑", "寅卯"], "甲乙子丑寅卯"),
            "ja": (make_asr([(0.0, 30.0, "甲乙"), (30.0, 60.0, LOOP)]), ["子丑", "寅卯"], "甲乙子丑寅卯"),
        }
        for language, (asr, halves, expected) in cases.items():
            with self.subTest(language=language):
                outcome = self.guard(asr, ramp(60.0), [make_run(halves[0], duration=1.0), make_run(halves[1], duration=1.0)], language=language)
                self.assertEqual(outcome.report["windows"][0]["status"], STATUS_ADOPTED)
                self.assertEqual(outcome.text, expected)
                self.assertEqual(outcome.segments[1]["text"], " ".join(halves) if language in ("en", "auto") else "".join(halves))

    def test_format_defects_in_either_half_revert_the_whole_window(self):
        # R1-01: odd sub-inference output never raises and never replaces the chunk, whichever half it is.
        samples = ramp(60.0)
        loop_words = [{"word": "安", "text": "安", "start": 30.0, "end": 30.2}]
        asr = SimpleNamespace(text=LOOP, segments=[{"start": 30.0, "end": 60.0, "text": LOOP, "words": loop_words}])
        base_events = [{"offset": 30.0, "chunk_seconds": 30.0, "reason": "ctc", "text_chars": 40}]

        def one_word(word, text="子"):
            return make_run(text, words=[word], duration=0.5)

        good = one_word({"word": "子", "text": "子", "start": 0.1, "end": 0.4})
        cases = {
            "start is None": (one_word({"word": "子", "text": "子", "start": None, "end": 0.4}), "invalid_words"),
            "end is missing": (one_word({"word": "子", "text": "子", "start": 0.1}), "invalid_words"),
            "start is not a number": (one_word({"word": "子", "text": "子", "start": "soon", "end": 0.4}), "invalid_words"),
            "start is infinite": (one_word({"word": "子", "text": "子", "start": float("inf"), "end": 0.4}), "invalid_timestamps"),
            "end is NaN": (one_word({"word": "子", "text": "子", "start": 0.1, "end": float("nan")}), "invalid_timestamps"),
            "word text is blank": (one_word({"word": "", "text": "  ", "start": 0.1, "end": 0.4}, text=""), "blank_words"),
            "word is not a mapping": (make_run("子", words=[None], duration=0.5), "invalid_words"),
            "words cover part of the text": (one_word({"word": "子", "text": "子", "start": 0.1, "end": 0.4}, text="子丑寅卯"), "words_text_mismatch"),
            "words carry more than the text": (one_word({"word": "子丑", "text": "子丑", "start": 0.1, "end": 0.4}, text="子"), "words_text_mismatch"),
            "text without any word": (make_run("子", words=[], duration=0.5), "missing_words"),
            "segments are missing": ((SegmentRun(SimpleNamespace(text="子", segments=None), 0.5, None), None), "missing_words"),
        }
        for label, (defective, expected) in cases.items():
            for position in (0, 1):
                with self.subTest(defect=label, half=position):
                    cohere_patch.set_alignment_fallbacks(list(base_events))
                    runs = [good, good]
                    runs[position] = defective
                    outcome = self.guard(asr, samples, runs)
                    window = outcome.report["windows"][0]
                    self.assertEqual((window["status"], window["review_required"]), (STATUS_REVERTED, True))
                    self.assertIn(expected, window["after"][position]["failures"])
                    self.assertEqual(window["failures"], window["after"][position]["failures"])
                    # Original text, words and timestamps stay; the CTC state is restored; the time is listed as discarded.
                    self.assertEqual(outcome.segments[0], asr.segments[0])
                    self.assertEqual((outcome.text, asr.text), (LOOP, LOOP))
                    self.assertEqual(outcome.alignment_fallbacks, base_events)
                    self.assertEqual(cohere_patch.get_alignment_fallbacks(), base_events)
                    self.assertEqual(outcome.report["seconds"]["rerun_discarded"], 1.0)
                    self.assertEqual(outcome.report["counts"]["adopted"], 0)
        # Normal control: the same shape without the defect is adopted.
        outcome = self.guard(asr, samples, [good, good])
        self.assertEqual(outcome.report["windows"][0]["status"], STATUS_ADOPTED)
        self.assertEqual([(word["text"], word["start"], word["end"]) for word in outcome.segments[0]["words"]], [("子", 30.1, 30.4), ("子", 45.1, 45.4)])

    def test_word_coverage_allows_punctuation_spacing_and_width_differences(self):
        # R1-01: words must carry the letters and digits of the ASR text; punctuation, spaces, case and
        # full-width forms may differ, because the upstream aligner drops tokens that carry no letter.
        asr = make_asr([(0.0, 30.0, LOOP)])

        def words_for(tokens, step=0.2):
            return [{"word": token, "text": token, "start": 0.1 + step * index, "end": 0.1 + step * index + 0.15} for index, token in enumerate(tokens)]

        cases = [
            ("zh", make_run("你好，世界。", words=words_for(["你", "好", "世", "界"]), duration=1.0)),
            ("en", make_run("Hello, world!", words=words_for(["Hello", "world"], step=0.4), duration=1.0)),
            ("en", make_run("ＡＢＣ 123", words=words_for(["abc", "123"], step=0.4), duration=1.0)),
        ]
        for language, half in cases:
            with self.subTest(language=language, text=half[0].result.text):
                outcome = self.guard(asr, ramp(30.0), [half, half], language=language)
                window = outcome.report["windows"][0]
                self.assertEqual((window["status"], window["failures"]), (STATUS_ADOPTED, []))
                separator = " " if language == "en" else ""
                self.assertEqual(outcome.segments[0]["text"], half[0].result.text + separator + half[0].result.text)

    def test_timestamps_within_tolerance_are_pulled_back_and_beyond_it_reverts(self):
        # R1-02: a word may end up to 20 ms past its half, but never past the window once merged.
        samples = ramp(2.0)
        asr = make_asr([(0.0, 2.0, "甲乙" * 8)])

        def one_word(start, end):
            return make_run("好", words=[{"word": "好", "text": "好", "start": start, "end": end}], duration=max(end, 0.0))

        outcome = self.guard(asr, samples, [one_word(0.9, 1.018), one_word(0.9, 1.018)])
        self.assertEqual(outcome.report["windows"][0]["status"], STATUS_ADOPTED)
        self.assertEqual([(word["start"], word["end"]) for word in outcome.segments[0]["words"]], [(0.9, 1.0), (1.9, 2.0)])
        outcome = self.guard(asr, samples, [one_word(-0.01, 0.4), one_word(0.0, 0.4)])
        self.assertEqual([(word["start"], word["end"]) for word in outcome.segments[0]["words"]], [(0.0, 0.4), (1.0, 1.4)])
        for start, end in ((-0.05, 0.4), (0.9, 1.05), (0.5, 0.4)):
            with self.subTest(start=start, end=end):
                outcome = self.guard(asr, samples, [one_word(start, end), one_word(0.0, 0.4)])
                window = outcome.report["windows"][0]
                self.assertEqual((window["status"], window["failures"]), (STATUS_REVERTED, ["invalid_timestamps"]))
                self.assertEqual(outcome.segments[0]["text"], "甲乙" * 8)

    def test_merged_timestamps_are_ordered_inside_the_window_and_leave_neighbours_alone(self):
        # R1-02: a window that starts off the grid and has an odd number of samples, between two untouched chunks.
        window_end = 12.0 + 1 / SR
        samples = ramp(20.0 + 1 / SR)
        asr = make_asr([(0.0, 10.0, "甲乙丙丁"), (10.0, window_end, "甲乙" * 8), (window_end, 20.0 + 1 / SR, "戊己庚辛")])
        first = make_run("子丑", words=[{"word": "子", "text": "子", "start": 0.0, "end": 0.3}, {"word": "丑", "text": "丑", "start": 0.9, "end": 1.0}], duration=1.0)
        second = make_run("寅卯", words=[{"word": "寅", "text": "寅", "start": 0.0, "end": 0.3}, {"word": "卯", "text": "卯", "start": 0.9, "end": 1.0005}], duration=1.0005)
        outcome = self.guard(asr, samples, [first, second])
        self.assertEqual(outcome.report["windows"][0]["status"], STATUS_ADOPTED)
        self.assertEqual(
            [(word["text"], word["start"], word["end"]) for word in outcome.segments[1]["words"]],
            [("子", 10.0, 10.3), ("丑", 10.9, 11.0), ("寅", 11.0, 11.3), ("卯", 11.9, 12.0)],
        )
        self.assertEqual([(segment["start"], segment["end"]) for segment in outcome.segments], [(0.0, 10.0), (10.0, window_end), (window_end, 20.0 + 1 / SR)])
        self.assertEqual([segment["text"] for segment in outcome.segments], ["甲乙丙丁", "子丑寅卯", "戊己庚辛"])
        self.assertEqual(outcome.text, "甲乙丙丁子丑寅卯戊己庚辛")

    def test_a_word_ending_on_the_last_sample_of_the_window_is_not_rounded_out_of_it(self):
        # R1-02: merged word times are reported to the millisecond. A word pulled back onto the last
        # sample of a window that ends between two milliseconds must not read as outside the window.
        window_end = 12.0 + 10 / SR  # 12.000625 s, which rounds up to 12.001
        samples = ramp(14.0)
        asr = make_asr([(0.0, 10.0, "甲乙丙丁"), (10.0, window_end, "甲乙" * 8)])
        last = {"word": "卯", "text": "卯", "start": 0.9, "end": 1.01}  # past its half (1.0003125 s) but within the tolerance
        runs = [make_run("子丑", duration=1.0), make_run("寅卯", words=[{"word": "寅", "text": "寅", "start": 0.0, "end": 0.3}, last], duration=1.01)]
        outcome = self.guard(asr, samples, runs)
        window = outcome.report["windows"][0]
        self.assertEqual((window["status"], window["failures"], window["merged"]["failures"]), (STATUS_ADOPTED, [], []))
        self.assertEqual(outcome.segments[1]["words"][-1], {"word": "卯", "text": "卯", "start": 11.9, "end": 12.001})
        # A merged time that is really outside the window is still refused.
        failures, _ = merged_window_failures("子丑寅卯", [{"start": 10.0, "end": 12.002}], window_start=10.0, window_end=window_end, thresholds=GuardThresholds())
        self.assertEqual(failures, ["merged_timestamps_invalid"])

    def test_a_joined_window_that_still_repeats_is_not_counted_as_fixed(self):
        # R1-02: four repeats in each half pass the half check; eight in the joined chunk is the original anomaly.
        samples = ramp(2.0)
        asr = make_asr([(0.0, 2.0, "甲乙" * 8)])
        outcome = self.guard(asr, samples, [compact_run("甲乙" * 4, duration=0.9), compact_run("甲乙" * 4, duration=0.9)])
        window = outcome.report["windows"][0]
        self.assertEqual([half["failures"] for half in window["after"]], [[], []])
        self.assertEqual((window["status"], window["failures"], window["merged"]["failures"]), (STATUS_REVERTED, ["merged_still_repeating"], ["merged_still_repeating"]))
        self.assertEqual(window["merged"]["signals"]["phrase_repeat"], 8)
        self.assertEqual(outcome.segments[0]["text"], "甲乙" * 8)
        # The same for a run of one character that only forms across the seam.
        seam = make_asr([(0.0, 2.0, LOOP)])
        outcome = self.guard(seam, samples, [compact_run("子丑" + "安" * 5, duration=0.9), compact_run("安" * 5 + "寅卯", duration=0.9)])
        self.assertEqual([half["failures"] for half in outcome.report["windows"][0]["after"]], [[], []])
        self.assertEqual(outcome.report["windows"][0]["failures"], ["merged_still_repeating"])
        self.assertEqual(outcome.segments[0]["text"], LOOP)
        # Normal repetition below the thresholds is still adopted.
        for first_text, second_text in (("非常非常", "非常非常"), ("對" * 4, "對" * 4)):
            with self.subTest(half=first_text):
                outcome = self.guard(seam, samples, [compact_run(first_text, duration=0.9), compact_run(second_text, duration=0.9)])
                self.assertEqual(outcome.report["windows"][0]["status"], STATUS_ADOPTED)
                self.assertEqual(outcome.segments[0]["text"], first_text + second_text)

    def test_a_phrase_starting_inside_another_repetition_still_triggers(self):
        # R2-01: the "甲乙" run starts inside the earlier "甲甲" hit, so the old scan missed its first occurrence.
        samples = ramp(2.0)
        for repeats, status in ((5, STATUS_ADOPTED), (4, STATUS_NOT_TRIGGERED)):
            with self.subTest(repeats=repeats):
                body = "甲甲甲" + "甲乙" * repeats
                outcome = self.guard(make_asr([(0.0, 2.0, body)]), samples, [compact_run(CLEAN[:2], duration=0.9), compact_run(CLEAN[2:4], duration=0.9)])
                if status == STATUS_NOT_TRIGGERED:
                    self.assertEqual(outcome.report["windows"], [])
                    self.assertEqual(outcome.segments[0]["text"], body)
                    continue
                window = outcome.report["windows"][0]
                self.assertEqual((window["strong"], window["before"]["phrase_repeat"], window["status"]), (["phrase_repeat"], 5, status))
                self.assertEqual(outcome.segments[0]["text"], CLEAN)
        # Across the seam: two and three repeats pass the half checks, the joined text reaches the threshold.
        outcome = self.guard(make_asr([(0.0, 2.0, "甲乙" * 8)]), samples, [compact_run("甲甲甲" + "甲乙" * 2, duration=0.9), compact_run("甲乙" * 3, duration=0.9)])
        window = outcome.report["windows"][0]
        self.assertEqual([half["signals"]["phrase_repeat"] for half in window["after"]], [2, 3])
        self.assertEqual((window["status"], window["failures"], window["merged"]["signals"]["phrase_repeat"]), (STATUS_REVERTED, ["merged_still_repeating"], 5))
        self.assertEqual(outcome.segments[0]["text"], "甲乙" * 8)

    def test_a_joined_window_with_two_auxiliary_signals_is_not_adopted(self):
        # R2-02: each half carries one auxiliary signal and passes; the joined window carries both.
        samples = ramp(2.0)
        asr = make_asr([(0.0, 2.0, "甲乙" * 8)])
        ctc = [{"offset": 0.0, "chunk_seconds": 1.0, "reason": "ctc", "text_chars": 10}]
        slow = compact_run(FAST[:10], duration=0.9)  # 10 characters in a 1 s half: below 12 per second
        fast = compact_run(FAST[10:26], duration=0.9)  # 16 characters in a 1 s half: above it
        slow_with_ctc = compact_run(FAST[:10], duration=0.9, fallbacks=ctc)
        for order, halves in (("ctc first", [slow_with_ctc, fast]), ("ctc second", [fast, slow_with_ctc])):
            with self.subTest(order=order):
                outcome = self.guard(asr, samples, halves)
                window = outcome.report["windows"][0]
                self.assertEqual([half["failures"] for half in window["after"]], [[], []])
                self.assertEqual((window["merged"]["signals"]["chars_per_second"], window["merged"]["signals"]["ctc_fallback"]), (13.0, True))
                self.assertEqual((window["status"], window["review_required"], window["failures"]), (STATUS_REVERTED, True, ["merged_still_suspect"]))
                self.assertEqual((outcome.segments[0], outcome.text), (asr.segments[0], "甲乙" * 8))
                self.assertEqual((outcome.alignment_fallbacks, cohere_patch.get_alignment_fallbacks()), ([], []))
                self.assertEqual((outcome.report["seconds"]["rerun_discarded"], len(self.transcribe.calls)), (1.0, 2))
        # One auxiliary signal in the joined window is not enough, whichever it is.
        for halves in ([slow_with_ctc, slow], [fast, fast]):
            with self.subTest(halves=[len(half[0].result.text) for half in halves]):
                outcome = self.guard(asr, samples, halves)
                self.assertEqual((outcome.report["windows"][0]["status"], outcome.report["windows"][0]["merged"]["failures"]), (STATUS_ADOPTED, []))

    def test_a_half_without_a_result_reverts_the_whole_window(self):
        # R2-03: the callback returns nothing and raises nothing. The other half is not adopted on its own.
        asr = make_asr([(0.0, 2.0, "甲乙" * 8)])
        good = compact_run(CLEAN[:2], duration=0.9)
        base_events = [{"offset": 0.0, "chunk_seconds": 2.0, "reason": "kept", "text_chars": 16}]

        def run_without(missing, samples):
            calls = []

            def transcribe(slice_):
                calls.append(len(slice_))
                self.now[0] += 0.3
                return None if len(calls) == missing else good[0]

            return self.guard(asr, samples, [], transcribe=transcribe), calls

        for missing in (1, 2):
            with self.subTest(missing_half=missing):
                cohere_patch.set_alignment_fallbacks(list(base_events))
                outcome, calls = run_without(missing, ramp(2.0))
                window = outcome.report["windows"][0]
                self.assertEqual([half["failures"] for half in window["after"]], [["missing_result"], []] if missing == 1 else [[], ["missing_result"]])
                self.assertEqual(
                    (window["status"], window["review_required"], window["failures"], window["merged"]),
                    (STATUS_REVERTED, True, ["missing_result"], {"failures": [], "signals": None}),
                )
                self.assertEqual((outcome.segments[0], outcome.text), (asr.segments[0], "甲乙" * 8))
                self.assertEqual((outcome.alignment_fallbacks, cohere_patch.get_alignment_fallbacks()), (base_events, base_events))
                self.assertEqual((outcome.report["seconds"]["rerun_discarded"], outcome.report["counts"]["adopted"]), (0.6, 0))
                self.assertEqual(calls, [SR, SR])
        # An empty result on a silent half is fine; a missing result is not, silent or not.
        silent = np.zeros(2 * SR, dtype=np.float32)
        outcome = self.guard(asr, silent, [make_run("", words=[], duration=0.9)] * 2)
        self.assertEqual(outcome.report["windows"][0]["status"], STATUS_ADOPTED)
        outcome, _ = run_without(2, silent)
        self.assertEqual(outcome.report["windows"][0]["failures"], ["missing_result"])

    def test_a_half_needing_ctc_together_with_a_high_char_rate_is_not_adopted(self):
        # R1-02: the CTC fallback a half needed is part of its signals, so two auxiliary signals reject it.
        samples = ramp(2.0)
        asr = make_asr([(0.0, 2.0, "甲乙" * 8)])
        ctc = [{"offset": 0.0, "chunk_seconds": 1.0, "reason": "ctc", "text_chars": 4}]
        fast = FAST[:17]  # 17 characters in a 1 s half: above the 12 characters per second auxiliary threshold

        def run(body, fallbacks=None):
            return compact_run(body, duration=0.9, fallbacks=fallbacks)

        outcome = self.guard(asr, samples, [run(fast, ctc), run(CLEAN)])
        window = outcome.report["windows"][0]
        self.assertEqual((window["status"], window["failures"]), (STATUS_REVERTED, ["still_suspect"]))
        self.assertEqual((window["after"][0]["signals"]["ctc_fallback"], window["after"][0]["ctc_fallbacks"]), (True, 1))
        self.assertGreater(window["after"][0]["signals"]["chars_per_second"], 12)
        # One auxiliary signal alone is fine, and re-run CTC events are kept with their global offset.
        outcome = self.guard(asr, samples, [run(CLEAN, ctc), run(CLEAN, ctc)])
        window = outcome.report["windows"][0]
        self.assertEqual(window["status"], STATUS_ADOPTED)
        self.assertEqual([half["signals"]["ctc_fallback"] for half in window["after"]], [True, True])
        self.assertEqual(
            outcome.alignment_fallbacks,
            [
                {"offset": 0.0, "chunk_seconds": 1.0, "reason": "ctc", "text_chars": 4, "generation_rerun": True},
                {"offset": 1.0, "chunk_seconds": 1.0, "reason": "ctc", "text_chars": 4, "generation_rerun": True},
            ],
        )
        outcome = self.guard(asr, samples, [run(fast), run(fast)])
        self.assertEqual(outcome.report["windows"][0]["status"], STATUS_ADOPTED)

    def test_timeout_is_judged_over_the_whole_window(self):
        # R1-03: one time budget per window, measured from one start for both halves and for the adoption.
        samples = ramp(2.0)
        asr = make_asr([(0.0, 2.0, "甲乙" * 8)])

        def run(seconds):
            return make_run(CLEAN[:2], seconds=seconds, duration=0.9)

        limits = GuardThresholds(rerun_timeout_seconds=1.0)
        outcome = self.guard(asr, samples, [run(0.75), run(0.75)], thresholds=limits)  # each half alone is under the limit
        window = outcome.report["windows"][0]
        self.assertEqual((window["status"], window["failures"]), (STATUS_REVERTED, ["timeout"]))
        self.assertEqual([half["failures"] for half in window["after"]], [[], ["timeout"]])
        self.assertEqual(outcome.report["seconds"], {"rerun_adopted": 0.0, "rerun_discarded": 1.5, "rerun_total": 1.5})
        self.assertEqual(outcome.segments[0]["text"], "甲乙" * 8)

        outcome = self.guard(asr, samples, [run(1.2), run(0.1)], thresholds=limits)  # first half over: the second is not run
        self.assertEqual(len(self.transcribe.calls), 1)
        self.assertEqual([half["failures"] for half in outcome.report["windows"][0]["after"]], [["timeout"], ["timeout"]])
        self.assertEqual(outcome.report["seconds"]["rerun_discarded"], 1.2)

        outcome = self.guard(asr, samples, [run(0.5), run(0.5)], thresholds=limits)  # exactly at the limit is not over
        self.assertEqual(outcome.report["windows"][0]["status"], STATUS_ADOPTED)
        self.assertEqual(outcome.report["seconds"], {"rerun_adopted": 1.0, "rerun_discarded": 0.0, "rerun_total": 1.0})
        outcome = self.guard(asr, samples, [run(0.5), run(0.51)], thresholds=limits)
        self.assertEqual((outcome.report["windows"][0]["status"], outcome.report["seconds"]["rerun_discarded"]), (STATUS_REVERTED, 1.01))

    def test_time_spent_validating_counts_against_the_window_budget(self):
        # R1-03: both halves return in time, validation pushes the window past its limit before adoption.
        samples = ramp(2.0)
        asr = make_asr([(0.0, 2.0, "甲乙" * 8)])
        ticks = iter([0.0, 0.0, 0.0, 0.4, 0.4, 0.4, 0.4, 0.8, 0.8, 1.05, 1.05, 1.05, 1.05])

        def plain(slice_):
            return make_run(CLEAN[:2], duration=0.9)[0]

        outcome = self.guard(asr, samples, [], transcribe=plain, clock=lambda: next(ticks), thresholds=GuardThresholds(rerun_timeout_seconds=1.0))
        window = outcome.report["windows"][0]
        self.assertEqual([half["failures"] for half in window["after"]], [[], []])
        self.assertEqual((window["status"], window["merged"]["failures"]), (STATUS_REVERTED, ["timeout"]))
        self.assertEqual(outcome.report["seconds"]["rerun_discarded"], 0.8)
        self.assertEqual(outcome.segments[0]["text"], "甲乙" * 8)

    def test_an_unexpected_guard_error_keeps_the_original_chunk(self):
        # Last resort: a defect inside the guard's own validation must not cost the chunk or leak the error.
        samples = ramp(2.0)
        asr = make_asr([(0.0, 2.0, "甲乙" * 8)])
        with patch("src.asr.cohere_guard.half_failures", side_effect=RuntimeError("bug in the guard")):
            outcome = self.guard(asr, samples, [make_run(CLEAN[:2], duration=0.9), make_run(CLEAN[:2], duration=0.9)])
        window = outcome.report["windows"][0]
        self.assertEqual((window["status"], window["review_required"], window["failures"], window["error"]), (STATUS_REVERTED, True, ["guard_error"], "RuntimeError"))
        self.assertNotIn("bug in the guard", json.dumps(outcome.report))
        self.assertEqual((outcome.segments[0]["text"], outcome.text), ("甲乙" * 8, "甲乙" * 8))
        self.assertEqual(outcome.report["seconds"]["rerun_discarded"], 0.5)


class TestChunkBoundaries(unittest.TestCase):
    def test_boundaries_follow_the_upstream_quiet_point_rule(self):
        samples = np.full(100 * SR, 0.5, dtype=np.float32)
        samples[int(32.3 * SR) : int(32.4 * SR)] = 0.0  # the quietest 0.1 s window inside the last 5 s
        spans = cohere_chunk_boundaries(samples, SR)
        self.assertEqual(spans[0], (0, 32 * SR + 3 * 1600))
        self.assertEqual(spans[-1][1], len(samples))
        self.assertEqual([start for start, _ in spans[1:]], [end for _, end in spans[:-1]], "chunks neither gap nor overlap")
        self.assertTrue(all(30 * SR <= end - start <= 35 * SR for start, end in spans[:-1]))
        self.assertEqual(cohere_chunk_boundaries(np.zeros(0, dtype=np.float32), SR), [])
        self.assertEqual(cohere_chunk_boundaries(np.ones(10 * SR, dtype=np.float32), SR), [(0, 10 * SR)])


class TestTranscribeIntegration(unittest.TestCase):
    def setUp(self):
        cohere_patch.reset_alignment_fallbacks()
        self.addCleanup(cohere_patch.reset_alignment_fallbacks)

    def _model(self):
        model = SimpleNamespace(sample_rate=SR)
        model.generate = lambda *args, **kwargs: SimpleNamespace(
            text="甲乙", segments=[{"start": 0.0, "end": 1.0, "text": "甲乙", "words": [{"word": "甲", "text": "甲", "start": 0.1, "end": 0.2}]}]
        )
        return model

    def test_guard_off_keeps_the_baseline_contract(self):
        cohere_patch.set_alignment_fallbacks([{"offset": 0.0, "reason": "left over by an earlier file"}])
        out = transcribe_cohere_mlx(self._model(), Path("x.wav"))
        self.assertEqual(sorted(out), ["alignment_fallbacks", "asr_non_punct_chars", "asr_seconds", "text", "words"])
        self.assertEqual((out["text"], out["alignment_fallbacks"]), ("甲乙", []))
        self.assertEqual(len(out["words"]), 1)

    def test_guard_on_calls_the_same_generate_and_folds_the_guard_cost_in_once(self):
        off_model, on_model = self._model(), self._model()
        outcome = SimpleNamespace(text="丙丁", segments=[], rerun_seconds=1.25, overhead_seconds=0.35, alignment_fallbacks=[], report={"enabled": True})
        with patch.object(off_model, "generate", wraps=off_model.generate) as off_generate:
            transcribe_cohere_mlx(off_model, Path("x.wav"))
        with patch.object(on_model, "generate", wraps=on_model.generate) as on_generate, patch(
            "src.asr.cohere_mlx._guard_output", return_value=outcome
        ) as guard:
            out = transcribe_cohere_mlx(on_model, Path("x.wav"), cohere_guard=GuardThresholds())
        self.assertEqual(on_generate.call_args_list, off_generate.call_args_list)
        guard.assert_called_once()
        self.assertEqual(out["cohere_guard"], {"enabled": True})
        self.assertEqual((out["text"], out["asr_non_punct_chars"], out["words"]), ("丙丁", 2, []))
        self.assertGreaterEqual(out["asr_seconds"], 1.6)  # 1.25 s sub-inference + 0.35 s rest of the guard, once

    def test_guard_stage_cost_is_split_and_counted_once(self):
        # R1-03: ``asr_seconds`` gains the whole guard stage (sub-inferences plus re-reading the audio,
        # scanning, validating and splicing) exactly once, and the report separates the two parts.
        model = SimpleNamespace(sample_rate=SR)

        def generate(audio, **kwargs):
            if isinstance(audio, str):  # the initial pass over the file
                return SimpleNamespace(text=LOOP, segments=[{"start": 0.0, "end": 2.0, "text": LOOP, "words": []}])
            words = [{"word": char, "text": char, "start": 0.1 * index, "end": 0.1 * index + 0.05} for index, char in enumerate(CLEAN[:2])]
            return SimpleNamespace(text=CLEAN[:2], segments=[{"start": 0.0, "end": 1.0, "text": CLEAN[:2], "words": words}])

        model.generate = generate
        ticks = iter(range(40))  # one second between reads of the clock in this module
        with patch("src.asr.cohere_mlx.perf_counter", side_effect=lambda: float(next(ticks))), patch(
            "src.asr.cohere_mlx._load_waveform", return_value=np.full(2 * SR, 0.1, dtype=np.float32)
        ) as load:
            out = transcribe_cohere_mlx(model, Path("x.wav"), cohere_guard=GuardThresholds())
        load.assert_called_once_with(Path("x.wav"), SR)
        seconds = out["cohere_guard"]["seconds"]
        self.assertLess(seconds["rerun_total"], 0.5)  # the guard's own clock sees almost no time pass here
        self.assertAlmostEqual(seconds["guard_total"], 5.0, delta=0.1)
        self.assertAlmostEqual(seconds["guard_overhead"] + seconds["rerun_total"], seconds["guard_total"], places=4)
        self.assertAlmostEqual(out["asr_seconds"], 6.0, delta=0.1)  # 1 s initial pass + the 5 s guard stage, once
        self.assertEqual((out["text"], len(out["words"])), (CLEAN[:2] * 2, 4))

    def test_invalid_guard_settings_fail_before_any_inference(self):
        model = self._model()
        with patch.object(model, "generate") as generate, self.assertRaises(ValueError):
            transcribe_cohere_mlx(model, Path("x.wav"), cohere_guard=GuardThresholds(max_rerun_ratio=2.0))
        generate.assert_not_called()


class TestGuardCliConfig(unittest.TestCase):
    def resolve(self, argv):
        args, parser = parse_args(argv)
        return resolve_cohere_guard(args, parser)

    def test_off_is_the_default_and_cli_overrides_yaml(self):
        self.assertIsNone(self.resolve(["cohere-2b-senko", "in.wav", "out.json"]))
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Path(tmpdir) / "cfg.yaml"
            cfg.write_text("cohere_guard: true\ncohere_guard_max_same_char: 12\ncohere_guard_max_rerun_windows: 2\n", encoding="utf-8")
            thresholds = self.resolve(["cohere-2b-senko", "in.wav", "out.json", "--config", str(cfg)])
            self.assertEqual((thresholds.max_same_char_run, thresholds.max_rerun_windows), (12, 2))
            overridden = self.resolve(["cohere-2b-senko", "in.wav", "out.json", "--config", str(cfg), "--cohere-guard-max-same-char", "8"])
            self.assertEqual((overridden.max_same_char_run, overridden.max_rerun_windows), (8, 2))
            self.assertIsNone(self.resolve(["cohere-2b-senko", "in.wav", "out.json", "--config", str(cfg), "--no-cohere-guard"]))

            off = Path(tmpdir) / "off.yaml"
            off.write_text("cohere_guard: false\n", encoding="utf-8")
            self.assertEqual(self.resolve(["cohere-2b-senko", "in.wav", "out.json", "--config", str(off), "--cohere-guard"]), GuardThresholds())

    def test_guard_is_rejected_for_backends_that_do_not_use_it(self):
        for backend in ("vibevoice", "cohere-2b-vllm-senko"):
            with self.subTest(backend=backend), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.resolve([backend, "in.wav", "out.json", "--cohere-guard"])
        for backend in ("cohere-2b-cuda-senko", "cohere-nano-cuda-senko"):
            with self.subTest(backend=backend):
                self.assertEqual(self.resolve([backend, "in.wav", "out.json", "--cohere-guard"]), GuardThresholds())

    def test_unusable_settings_are_a_cli_error(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.resolve(["cohere-2b-senko", "in.wav", "out.json", "--cohere-guard", "--cohere-guard-max-rerun-ratio", "2"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.resolve(["cohere-2b-senko", "in.wav", "out.json", "--config", str(self._yaml("cohere_guard: true\ncohere_guard_max_same_char: null\n"))])
        with self.assertRaises(ValueError):
            parse_args(["cohere-2b-senko", "in.wav", "out.json", "--config", str(self._yaml("cohere_guard_max_same_char: many"))])

    def _yaml(self, body: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "cfg.yaml"
        path.write_text(body, encoding="utf-8")
        return path

    def test_effective_config_names_follow_the_options(self):
        config = cohere_guard_effective_config(GuardThresholds(max_same_char_run=11))
        self.assertEqual(config["cohere_guard_max_same_char"], 11)
        self.assertEqual(config["cohere_guard_max_rerun_ratio"], DEFAULT_MAX_RERUN_RATIO)
        self.assertEqual(len(config), 7)

    def test_modules_import_without_mlx(self):
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys; import src.asr.cohere_guard, src.asr.cohere_mlx, src.eval.attribution, "
            "scripts.benchmark, scripts.attribute_errors; "
            "assert 'mlx' not in sys.modules and 'mlx_audio' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code], env={"PYTHONPATH": str(repo_root), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=False
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_benchmark_main_forwards_guard_to_cuda_and_hybrid(self):
        from scripts.benchmark import main as benchmark_main

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            wav_path = root / "in.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 16000)

            cuda_calls: list[dict[str, object]] = []
            hybrid_calls: list[dict[str, object]] = []

            def fake_cuda(audio, **kwargs):
                cuda_calls.append(dict(kwargs))
                return {"processing_seconds": 0.5, "models": {}, "cohere_guard": {"counts": {"adopted": 0}}}

            def fake_hybrid(audio, **kwargs):
                hybrid_calls.append(dict(kwargs))
                return {"processing_seconds": 0.5, "models": {}, "cohere_guard": {"counts": {"adopted": 0}}}

            with (
                patch("scripts.benchmark.run_cohere_cuda_senko", side_effect=fake_cuda),
                patch("scripts.benchmark.run_hybrid_cohere_vibevoice", side_effect=fake_hybrid),
            ):
                benchmark_main(["cohere-2b-cuda-senko", str(wav_path), str(root / "cuda.json"), "--cohere-guard"])
                benchmark_main(["hybrid-cohere-vibevoice", str(wav_path), str(root / "hyb.json"), "--cohere-guard"])

            self.assertEqual(cuda_calls[0].get("cohere_guard"), GuardThresholds())
            self.assertEqual(hybrid_calls[0].get("cohere_guard"), GuardThresholds())
            cuda_out = json.loads((root / "cuda.json").read_text(encoding="utf-8"))
            self.assertTrue(cuda_out["provenance"]["effective_config"]["cohere_guard"])
            hyb_out = json.loads((root / "hyb.json").read_text(encoding="utf-8"))
            self.assertTrue(hyb_out["provenance"]["effective_config"]["cohere_guard"])


if __name__ == "__main__":
    unittest.main()
