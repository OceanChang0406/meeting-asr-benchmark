import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import src.asr.cohere_patch as cohere_patch
from scripts.benchmark import load_dotenv

from src.alignment.aligner import (
    align_words_to_turns,
    compute_centroid_similarity,
    cosine_similarity,
    is_non_speech_event,
)
from src.asr.cohere_patch import (
    apply_cohere_alignment_patch,
    count_non_punct_chars,
    get_alignment_fallbacks,
    group_word_pieces_fixed,
    linear_fallback_align,
    reset_alignment_fallbacks,
)
from src.diarization.pyannote_runner import (
    annotation_to_turns,
    resolve_torch_device,
    run_pyannote_diarization,
)
from src.routing.hybrid_router import (
    build_hybrid_segments,
    compute_vibevoice_max_tokens,
    detect_vibevoice_hallucination,
    map_local_speakers_to_global,
    splice_hybrid_turns,
    summarize_fallback_windows,
)
from src.routing.overlap_detector import build_fallback_windows, enforce_fallback_budget


class TestCoherePatch(unittest.TestCase):
    def test_dense_fallback_never_leaves_chunk(self):
        from unittest.mock import Mock
        from src.asr.cohere_patch import linear_fallback_align

        tokenizer = Mock()
        tokenizer.encode.return_value.tokens = ["▁a"] * 100
        tokenizer.decode.return_value = "a"
        for duration in (0.0, 0.0027):
            words = linear_fallback_align(tokenizer, "a", "en", duration, offset=1.0006)
            self.assertEqual(len(words), 100)
            last = 1.0006
            for word in words:
                self.assertLessEqual(last, word["start"])
                self.assertLessEqual(word["start"], word["end"])
                last = word["end"]
            self.assertLessEqual(last, 1.0006 + duration)

    def test_utf8_byte_fallback_reassembly(self):
        # "卡" in UTF-8 is E5 8D A1; "臉" is E8 87 89
        pieces = ["▁", "你", "要", "<0xE5>", "<0x8D>", "<0xA1>", "機", "<0xE8>", "<0x87>", "<0x89>"]
        groups = group_word_pieces_fixed(pieces, "zh")
        self.assertEqual(
            groups,
            [["▁"], ["你"], ["要"], ["<0xE5>", "<0x8D>", "<0xA1>"], ["機"], ["<0xE8>", "<0x87>", "<0x89>"]],
        )

    def test_ascii_subwords_merged_in_zh(self):
        pieces = ["是", "一", "個", "▁cont", "roller", "跟", "▁W", "▁I", "▁4", "8", "5"]
        groups = group_word_pieces_fixed(pieces, "zh")
        self.assertEqual(
            groups,
            [["是"], ["一"], ["個"], ["▁cont", "roller"], ["跟"], ["▁W"], ["▁I"], ["▁4", "8", "5"]],
        )

    def test_non_cjk_preserved(self):
        pieces = ["▁hello", "▁wor", "ld"]
        self.assertEqual(group_word_pieces_fixed(pieces, "en"), [["▁hello"], ["▁wor", "ld"]])

    def test_count_non_punct_chars(self):
        self.assertEqual(count_non_punct_chars("你好，世界！ Wiegand 26。"), 13)

    def test_linear_fallback_align_monotonic_and_preserves_chars(self):
        class _TokResult:
            def __init__(self, tokens):
                self.tokens = tokens

        class _MockTokenizer:
            def __init__(self):
                self._id_to_tok = ["你", "好", "，", "<0xE4>", "<0xB8>", "<0x96>", "界"]
                self._tok_to_id = {t: i for i, t in enumerate(self._id_to_tok)}

            def encode(self, _text, add_special_tokens=False):
                return _TokResult(self._id_to_tok)

            def token_to_id(self, tok):
                return self._tok_to_id[tok]

            def decode(self, ids, skip_special_tokens=False):
                toks = [self._id_to_tok[i] for i in ids]
                if toks == ["<0xE4>", "<0xB8>", "<0x96>"]:
                    return "世"
                return "".join(toks)

        words = linear_fallback_align(_MockTokenizer(), "你好，世界", "zh", chunk_seconds=4.0, offset=10.0)
        self.assertEqual("".join(w["text"] for w in words), "你好世界")
        self.assertEqual(words[0]["start"], 10.0)
        self.assertEqual(words[-1]["end"], 14.0)
        for prev, nxt in zip(words, words[1:]):
            self.assertLessEqual(prev["end"], nxt["start"])

        reset_alignment_fallbacks()
        self.assertEqual(get_alignment_fallbacks(), [])

    def test_apply_cohere_alignment_patch_intercepts_value_error_and_records_fallback(self):
        class _DummyTok:
            def __init__(self):
                self._id_to_tok = ["你", "好"]
                self._tok_to_id = {t: i for i, t in enumerate(self._id_to_tok)}

            def encode(self, _text, add_special_tokens=False):
                return types.SimpleNamespace(tokens=self._id_to_tok)

            def token_to_id(self, tok):
                return self._tok_to_id[tok]

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self._id_to_tok[i] for i in ids)

        class _FakeWordAligner:
            call_count = 0

            def __init__(self):
                self.tokenizer = _DummyTok()

            def align(self, text, language, logits, boundary_logits, length, offset=0.0):
                _FakeWordAligner.call_count += 1
                raise ValueError("ctc_spans empty")

        fake_align_mod = types.ModuleType("mlx_audio.stt.models.cohere_asr_v2.alignment")
        fake_align_mod._group_word_pieces = lambda *a, **k: []
        fake_align_mod.WordAligner = _FakeWordAligner

        fake_v2 = types.ModuleType("mlx_audio.stt.models.cohere_asr_v2")
        fake_v2.alignment = fake_align_mod
        fake_models = types.ModuleType("mlx_audio.stt.models")
        fake_models.cohere_asr_v2 = fake_v2
        fake_stt = types.ModuleType("mlx_audio.stt")
        fake_stt.models = fake_models
        fake_root = types.ModuleType("mlx_audio")
        fake_root.stt = fake_stt

        saved_patched = cohere_patch._PATCHED
        try:
            cohere_patch._PATCHED = False
            reset_alignment_fallbacks()
            with patch.dict(
                sys.modules,
                {
                    "mlx_audio": fake_root,
                    "mlx_audio.stt": fake_stt,
                    "mlx_audio.stt.models": fake_models,
                    "mlx_audio.stt.models.cohere_asr_v2": fake_v2,
                    "mlx_audio.stt.models.cohere_asr_v2.alignment": fake_align_mod,
                },
            ):
                apply_cohere_alignment_patch()
                first_wrapped = fake_align_mod.WordAligner.align
                apply_cohere_alignment_patch()
                self.assertIs(fake_align_mod.WordAligner.align, first_wrapped)
                self.assertIs(fake_align_mod._group_word_pieces, group_word_pieces_fixed)

                aligner = _FakeWordAligner()
                fallback_words = aligner.align("你好", "zh", None, None, 200, offset=5.0)
                self.assertEqual([w["text"] for w in fallback_words], ["你", "好"])
                self.assertEqual(fallback_words[0]["start"], 5.0)
                self.assertEqual(fallback_words[-1]["end"], 7.0)
                records = get_alignment_fallbacks()
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["chunk_seconds"], 2.0)
                self.assertEqual(records[0]["offset"], 5.0)
        finally:
            reset_alignment_fallbacks()
            cohere_patch._PATCHED = saved_patched


class TestAligner(unittest.TestCase):
    def test_nested_words_preserve_turn_extent(self):
        from src.alignment.aligner import align_words_to_turns

        words = [dict(start=1, end=5, text="甲"), dict(start=2, end=3, text="乙")]
        turn = align_words_to_turns(words, [dict(start=0, end=6, speaker="a")])["turns"][0]
        self.assertEqual((turn["start"], turn["end"]), (1, 5))
        clipped = align_words_to_turns([dict(start=2, end=1, text="甲")], [])["turns"][0]
        self.assertEqual((clipped["start"], clipped["end"]), (2, 2))

    def test_nearest_neighbor_and_pause_snap(self):
        turns = [
            {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_01"},
            {"start": 2.1, "end": 4.0, "speaker": "SPEAKER_02"},
        ]
        # Word "面" sits right after turn 1 with tight gap to "裡", followed by pause before SPEAKER_02 starts.
        words = [
            {"start": 1.50, "end": 1.98, "text": "裡"},
            {"start": 2.01, "end": 2.15, "text": "面"},
            {"start": 2.60, "end": 3.00, "text": "好"},
            {"start": 4.20, "end": 4.35, "text": "的"},  # outside turn 2 by 0.2s -> recovered
        ]
        res = align_words_to_turns(words, turns)
        self.assertEqual(res["unassigned_words"], 0)
        self.assertEqual([w["speaker"] for w in res["words"]], ["SPEAKER_01", "SPEAKER_01", "SPEAKER_02", "SPEAKER_02"])
        self.assertEqual(len(res["turns"]), 2)
        self.assertEqual(res["turns"][0]["text"], "裡面")
        self.assertEqual(res["turns"][1]["text"], "好的")

    def test_micro_island_smoothing(self):
        turns = [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_01"},
            {"start": 1.0, "end": 1.2, "speaker": "SPEAKER_02"},
            {"start": 1.2, "end": 2.5, "speaker": "SPEAKER_01"},
        ]
        words = [
            {"start": 0.2, "end": 0.9, "text": "我"},
            {"start": 1.0, "end": 1.2, "text": "們"},
            {"start": 1.3, "end": 1.9, "text": "好"},
        ]
        res = align_words_to_turns(words, turns)
        self.assertEqual(len(res["turns"]), 1)
        self.assertEqual(res["turns"][0]["speaker"], "SPEAKER_01")
        self.assertEqual(res["turns"][0]["text"], "我們好")

    def test_non_speech_event_detection(self):
        self.assertTrue(is_non_speech_event("[Silence]"))
        self.assertTrue(is_non_speech_event(" [Environmental Sounds] "))
        self.assertFalse(is_non_speech_event("你好[Silence]"))

    def test_centroid_similarity(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.6, 0.8]), 0.6, places=4)
        sims = compute_centroid_similarity({"SPEAKER_01": [1.0, 0.0], "SPEAKER_02": [0.6, 0.8]})
        self.assertAlmostEqual(sims["SPEAKER_01__SPEAKER_02"], 0.6, places=4)

    def test_step2_pause_snap_is_order_independent(self):
        turns = [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_01"},
            {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_02"},
            {"start": 2.0, "end": 3.0, "speaker": "SPEAKER_03"},
        ]
        # Word 2 (`0.87-1.20`) initially maps to SPEAKER_02 (0.20s overlap vs 0.13s), then flips to
        # SPEAKER_01 via trailing spillover (tight gap 0.02 <= 0.06 after word 1, pause 0.40 before word 3).
        # Word 3 (`1.60-1.90`) initially maps to SPEAKER_02, then flips to SPEAKER_03 via leading
        # spillover (pause 0.40 after word 2, tight gap 0.02 <= 0.06 before word 4).
        words = [
            {"start": 0.10, "end": 0.40, "text": "零"},
            {"start": 0.50, "end": 0.85, "text": "一"},
            {"start": 0.87, "end": 1.20, "text": "二"},
            {"start": 1.60, "end": 1.90, "text": "三"},
            {"start": 1.92, "end": 2.18, "text": "四"},
            {"start": 2.25, "end": 2.60, "text": "五"},
        ]
        res = align_words_to_turns(words, turns)
        self.assertEqual(
            [w["speaker"] for w in res["words"]],
            ["SPEAKER_01", "SPEAKER_01", "SPEAKER_01", "SPEAKER_03", "SPEAKER_03", "SPEAKER_03"],
        )

    def test_long_pause_splits_same_speaker_turns(self):
        turns = [{"start": 0.0, "end": 10.0, "speaker": "SPEAKER_01"}]
        words = [
            {"start": 0.5, "end": 1.0, "text": "第一句"},
            {"start": 1.5, "end": 2.0, "text": "接續"},  # gap 0.5s < 1.5s -> same turn
            {"start": 4.0, "end": 4.5, "text": "第二句"},  # gap 2.0s >= 1.5s -> split turn
        ]
        res = align_words_to_turns(words, turns, turn_pause_split=1.5)
        self.assertEqual(
            [(t["start"], t["end"], t["text"]) for t in res["turns"]],
            [(0.5, 2.0, "第一句接續"), (4.0, 4.5, "第二句")],
        )


class _DummySegment:
    def __init__(self, start: float, end: float):
        self.start = start
        self.end = end


class _DummyAnnotation:
    def __init__(self, items):
        self._items = items

    def itertracks(self, yield_label: bool = False):
        for seg, spk in self._items:
            yield seg, None, spk


class TestPyannoteRunner(unittest.TestCase):
    def test_annotation_to_turns_sorted(self):
        ann = _DummyAnnotation([(_DummySegment(3.2, 5.0), "SPEAKER_01"), (_DummySegment(0.5, 2.0), "SPEAKER_00")])
        turns = annotation_to_turns(ann)
        self.assertEqual(
            turns,
            [
                {"start": 0.5, "end": 2.0, "speaker": "SPEAKER_00"},
                {"start": 3.2, "end": 5.0, "speaker": "SPEAKER_01"},
            ],
        )

    def test_resolve_torch_device_explicit(self):
        self.assertEqual(resolve_torch_device("cpu"), "cpu")
        self.assertEqual(resolve_torch_device("cuda"), "cuda")
        fake_cuda = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: True),
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        )
        with patch.dict(sys.modules, {"torch": fake_cuda}):
            self.assertEqual(resolve_torch_device("auto"), "cuda")

        fake_mps = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
        )
        with patch.dict(sys.modules, {"torch": fake_mps}):
            self.assertEqual(resolve_torch_device("auto"), "mps")

        fake_cpu = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        )
        with patch.dict(sys.modules, {"torch": fake_cpu}):
            self.assertEqual(resolve_torch_device("auto"), "cpu")

    def test_mps_to_cpu_fallback_on_runtime_error(self):
        import wave

        class _MockPipeline:
            def __init__(self):
                self.device = "mps"

            def to(self, dev):
                self.device = dev.type

            def __call__(self, _audio):
                if self.device == "mps":
                    raise RuntimeError("MPS failure")

                class _Out:
                    speaker_diarization = _DummyAnnotation([(_DummySegment(0.1, 0.9), "SPEAKER_00")])
                    exclusive_speaker_diarization = _DummyAnnotation([(_DummySegment(0.1, 0.9), "SPEAKER_00")])

                return _Out()

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "test.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 16000)

            res = run_pyannote_diarization(_MockPipeline(), wav_path, device_used="mps", allow_cpu_fallback=True)
            self.assertEqual(res["device_used"], "cpu")
            self.assertEqual(res["exclusive_speakers_detected"], 1)


class TestHybridRouting(unittest.TestCase):
    def test_capped_fallback_preserves_overlap_seconds(self):
        from src.routing.overlap_detector import build_fallback_windows

        windows = build_fallback_windows(
            [dict(start=4, end=6), dict(start=9, end=11)], 15, [], max_window_seconds=10.0
        )
        self.assertEqual([w["overlap_seconds"] for w in windows], [3.0, 1.0])

    def test_capped_fallback_float_boundary(self):
        from src.routing.overlap_detector import build_fallback_windows

        windows = build_fallback_windows(
            [dict(start=0.1, end=0.30000000000000004), dict(start=0.25, end=0.3)],
            1.0, [], pad_seconds=0.0, merge_gap=0.0, max_window_seconds=0.1,
        )
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["start"], 0.1)
        self.assertEqual(windows[0]["end"], windows[1]["start"])
        self.assertAlmostEqual(windows[1]["end"], 0.3)
        for window in windows:
            self.assertAlmostEqual(window["end"] - window["start"], 0.1)
        self.assertAlmostEqual(sum(w["overlap_seconds"] for w in windows), 0.25)

    def test_capped_fallback_windows_do_not_overlap(self):
        from src.routing.overlap_detector import build_fallback_windows
        for cap in (10.0, 0.5):
            windows = build_fallback_windows(
                [dict(start=4, end=6), dict(start=9, end=11)], 15, [], max_window_seconds=cap
            )
            self.assertEqual((windows[0]["start"], windows[-1]["end"]), (0, 15))
            self.assertTrue(all(0 < w["end"] - w["start"] <= cap for w in windows))
            for left, right in zip(windows, windows[1:]):
                self.assertEqual(left["end"], right["start"])

    def test_build_fallback_windows_merges_and_snaps_to_pause(self):
        words = [
            {"start": 10.0, "end": 10.4, "text": "你"},
            {"start": 10.42, "end": 10.8, "text": "好"},
            {"start": 11.2, "end": 11.6, "text": "我"},  # pause 10.8..11.2 (mid 11.0)
            {"start": 25.0, "end": 25.4, "text": "好"},
            {"start": 25.7, "end": 26.0, "text": "的"},  # pause 25.4..25.7 (mid 25.55)
        ]
        overlaps = [{"start": 15.0, "end": 16.0}, {"start": 20.0, "end": 21.0}]
        windows = build_fallback_windows(
            overlaps, audio_duration=30.0, words=words, pad_seconds=4.0, merge_gap=4.0, snap_tolerance=1.5
        )
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["overlap_count"], 2)
        self.assertAlmostEqual(windows[0]["overlap_seconds"], 2.0, places=3)
        self.assertAlmostEqual(windows[0]["start"], 11.0, places=3)
        self.assertAlmostEqual(windows[0]["end"], 25.55, places=3)

    def test_build_fallback_windows_min_overlap_and_max_cap(self):
        words = [
            {"start": 10.0, "end": 10.5, "text": "A"},
            {"start": 11.0, "end": 11.5, "text": "B"},
            {"start": 25.0, "end": 25.5, "text": "C"},
            {"start": 26.0, "end": 26.5, "text": "D"},
        ]
        overlaps = [
            {"start": 3.0, "end": 3.4},   # total overlap 0.4s -> filtered by min_window_overlap_sec=0.8
            {"start": 15.0, "end": 16.5}, # overlap 1.5s
            {"start": 32.0, "end": 33.5}, # overlap 1.5s; distance > max_window_seconds=20 so won't merge
        ]
        windows = build_fallback_windows(
            overlaps,
            audio_duration=50.0,
            words=words,
            pad_seconds=4.0,
            merge_gap=20.0,
            min_window_overlap_sec=0.8,
            max_window_seconds=20.0,
        )
        self.assertEqual(len(windows), 2)
        self.assertTrue(all(w["duration"] <= 20.0 for w in windows))
        self.assertTrue(all(w["overlap_seconds"] >= 0.8 for w in windows))

    def test_map_local_speakers_to_global_cosine(self):
        local_turns = [
            {"start": 1.0, "end": 3.0, "speaker": "0", "text": "你好"},
            {"start": 3.1, "end": 5.0, "speaker": "1", "text": "謝謝"},
        ]
        local_centroids = {"0": [0.1, 0.99], "1": [0.99, 0.1]}
        global_centroids = {"SPEAKER_01": [1.0, 0.0], "SPEAKER_02": [0.0, 1.0]}
        mapping, _ = map_local_speakers_to_global(local_turns, local_centroids, global_centroids, [])
        self.assertEqual(mapping, {"0": "SPEAKER_02", "1": "SPEAKER_01"})

    def test_hybrid_nested_word_preserves_end_and_pause_boundary(self):
        words = [dict(start=a, end=b, text="x", speaker="A")
                 for a, b in [(0, 3), (1, 1.2), (3.1, 4), (6, 7)]]
        turns = splice_hybrid_turns(words, [])
        self.assertEqual([(t["start"], t["end"]) for t in turns], [(0, 4), (6, 7)])
        self.assertEqual(splice_hybrid_turns(words[:2], [])[0]["end"], 3)

    def test_splice_hybrid_turns(self):
        fast_words = [
            {"start": 0.5, "end": 1.0, "speaker": "SPEAKER_01", "text": "前"},
            {"start": 1.0, "end": 1.5, "speaker": "SPEAKER_01", "text": "段"},
            {"start": 5.2, "end": 5.6, "speaker": "SPEAKER_01", "text": "覆蓋"},
            {"start": 10.2, "end": 10.6, "speaker": "SPEAKER_01", "text": "後"},
            {"start": 10.6, "end": 11.0, "speaker": "SPEAKER_01", "text": "段"},
        ]
        windows = [
            {
                "start": 5.0,
                "end": 9.0,
                "mapped_turns": [
                    {"start": 5.1, "end": 6.5, "speaker": "SPEAKER_01", "text": "測試"},
                    {"start": 6.6, "end": 8.0, "speaker": "SPEAKER_02", "text": "插話"},
                    {"start": 8.5, "end": 8.4, "speaker": "SPEAKER_01", "text": "反轉"},
                    {"start": 8.6, "end": 8.9, "speaker": "SPEAKER_01", "text": "   "},
                ],
            }
        ]
        spliced = splice_hybrid_turns(fast_words, windows)
        self.assertEqual(
            [(t["speaker"], t["text"], t["source"]) for t in spliced],
            [
                ("SPEAKER_01", "前段", "cohere"),
                ("SPEAKER_01", "測試", "vibevoice"),
                ("SPEAKER_02", "插話", "vibevoice"),
                ("SPEAKER_01", "後段", "cohere"),
            ],
        )

    def test_enforce_fallback_budget_under_budget(self):
        windows = [
            {"start": 0.0, "end": 10.0, "duration": 10.0, "overlap_seconds": 1.2},
            {"start": 20.0, "end": 30.0, "duration": 10.0, "overlap_seconds": 2.0},
        ]
        selected, dropped = enforce_fallback_budget(windows, 100.0, max_fallback_ratio=0.35)
        self.assertEqual(selected, windows)
        self.assertEqual(dropped, [])

    def test_enforce_fallback_budget_selects_most_severe_chronologically(self):
        windows = [
            {"start": 10.0, "end": 25.0, "duration": 15.0, "overlap_seconds": 1.2},
            {"start": 30.0, "end": 45.0, "duration": 15.0, "overlap_seconds": 3.5},
            {"start": 60.0, "end": 75.0, "duration": 15.0, "overlap_seconds": 2.4},
        ]
        selected, dropped = enforce_fallback_budget(windows, 100.0, max_fallback_ratio=0.35)
        self.assertEqual([w["start"] for w in selected], [30.0, 60.0])
        self.assertEqual([w["start"] for w in dropped], [10.0])

    def test_enforce_fallback_budget_zero_ratio_drops_all(self):
        windows = [{"start": 10.0, "end": 25.0, "duration": 15.0, "overlap_seconds": 1.2}]
        selected, dropped = enforce_fallback_budget(windows, 100.0, max_fallback_ratio=0.0)
        self.assertEqual(selected, [])
        self.assertEqual(dropped, windows)

    def test_compute_vibevoice_max_tokens_bounds(self):
        self.assertEqual(compute_vibevoice_max_tokens(0.0), 256)
        self.assertEqual(compute_vibevoice_max_tokens(10.0), 368)
        self.assertEqual(compute_vibevoice_max_tokens(60.0), 1568)
        self.assertEqual(compute_vibevoice_max_tokens(300.0), 4096)

    def test_splice_hybrid_turns_preserves_fast_path_when_window_empty(self):
        fast_words = [
            {"start": 0.5, "end": 1.0, "speaker": "SPEAKER_01", "text": "前"},
            {"start": 5.2, "end": 5.6, "speaker": "SPEAKER_01", "text": "保留一"},
            {"start": 12.2, "end": 12.6, "speaker": "SPEAKER_02", "text": "保留二"},
        ]
        windows = [
            {"start": 5.0, "end": 9.0, "mapped_turns": []},
            {
                "start": 12.0,
                "end": 15.0,
                "mapped_turns": [
                    {"start": 13.5, "end": 13.0, "speaker": "SPEAKER_01", "text": "反轉"},
                    {"start": 14.0, "end": 14.5, "speaker": "SPEAKER_01", "text": "   "},
                ],
            },
        ]
        spliced = splice_hybrid_turns(fast_words, windows)
        self.assertEqual(
            [(t["speaker"], t["text"], t["source"]) for t in spliced],
            [
                ("SPEAKER_01", "前", "cohere"),
                ("SPEAKER_01", "保留一", "cohere"),
                ("SPEAKER_02", "保留二", "cohere"),
            ],
        )

    def test_splice_hybrid_turns_reverts_single_speaker_override(self):
        fast_words = [
            {"start": 5.0, "end": 5.8, "speaker": "SPEAKER_02", "text": "提問"},
            {"start": 6.0, "end": 7.0, "speaker": "SPEAKER_01", "text": "回答"},
        ]
        windows = [
            {
                "start": 4.5,
                "end": 7.5,
                "mapped_turns": [
                    {"start": 5.0, "end": 7.0, "speaker": "SPEAKER_01", "text": "錯併成單人"},
                ],
            }
        ]
        spliced = splice_hybrid_turns(fast_words, windows)
        self.assertEqual(
            [(t["speaker"], t["text"], t["source"]) for t in spliced],
            [("SPEAKER_02", "提問", "cohere"), ("SPEAKER_01", "回答", "cohere")],
        )

    def test_detect_vibevoice_hallucination_catches_rate_and_repetition(self):
        normal = [{"start": 0.0, "end": 5.0, "text": "請問這一台控制器支援幾種通訊協議"}]
        self.assertIsNone(detect_vibevoice_hallucination(normal, 5.0))

        fast_loop = [{"start": 0.0, "end": 5.0, "text": "對" * 100}]
        self.assertEqual(detect_vibevoice_hallucination(fast_loop, 5.0), "excessive_char_rate")

        slow_loop = [{"start": 0.0, "end": 10.0, "text": "那個，" * 25}]
        self.assertEqual(detect_vibevoice_hallucination(slow_loop, 10.0), "repetition_hallucination")

    def test_splice_hybrid_turns_reverts_hallucinated_window(self):
        fast_words = [
            {"start": 5.0, "end": 5.8, "speaker": "SPEAKER_02", "text": "提問"},
            {"start": 6.0, "end": 7.0, "speaker": "SPEAKER_01", "text": "回答"},
        ]
        windows = [
            {
                "start": 4.5,
                "end": 12.1,
                "mapped_turns": [
                    {"start": 5.0, "end": 6.0, "speaker": "SPEAKER_02", "text": "正常問句"},
                    {"start": 6.0, "end": 12.0, "speaker": "SPEAKER_01", "text": "那個，" * 60},
                ],
            }
        ]
        spliced = splice_hybrid_turns(fast_words, windows)
        self.assertEqual(
            [(t["speaker"], t["text"], t["source"]) for t in spliced],
            [("SPEAKER_02", "提問", "cohere"), ("SPEAKER_01", "回答", "cohere")],
        )

    def test_build_hybrid_segments_preserves_cohere_words_and_vibevoice_turns(self):
        fast_words = [
            {"start": 0.5, "end": 1.0, "speaker": "SPEAKER_01", "text": "前"},
            {"start": 5.2, "end": 5.6, "speaker": "SPEAKER_01", "text": "覆蓋"},
            {"start": 10.2, "end": 10.6, "speaker": "SPEAKER_01", "text": "後"},
        ]
        windows = [
            {
                "start": 5.0,
                "end": 9.0,
                "mapped_turns": [
                    {"start": 5.1, "end": 6.5, "speaker": "SPEAKER_01", "text": "測試"},
                    {"start": 6.6, "end": 8.0, "speaker": "SPEAKER_02", "text": "插話"},
                ],
            }
        ]
        segs = build_hybrid_segments(fast_words, windows)
        self.assertEqual(
            [(s["speaker"], s["text"], s["source"]) for s in segs],
            [
                ("SPEAKER_01", "前", "cohere"),
                ("SPEAKER_01", "測試", "vibevoice"),
                ("SPEAKER_02", "插話", "vibevoice"),
                ("SPEAKER_01", "後", "cohere"),
            ],
        )

    def test_summarize_fallback_windows_metrics(self):
        windows = [
            {"duration": 20.0, "vibevoice_seconds": 15.0, "reverted_to_fast_path": False},
            {"duration": 10.0, "vibevoice_seconds": 3.5, "reverted_to_fast_path": True},
            {"duration": 10.0, "vibevoice_seconds": 2.5, "reverted_to_fast_path": True},
        ]
        summary = summarize_fallback_windows(windows, 200.0)
        self.assertEqual(summary["executed_fallback_windows_count"], 3)
        self.assertEqual(summary["accepted_fallback_windows_count"], 1)
        self.assertEqual(summary["reverted_fallback_windows_count"], 2)
        self.assertAlmostEqual(summary["fallback_acceptance_rate"], 0.3333, places=4)
        self.assertAlmostEqual(summary["effective_fallback_audio_seconds"], 20.0, places=3)
        self.assertAlmostEqual(summary["effective_fallback_ratio"], 0.1, places=4)
        self.assertAlmostEqual(summary["discarded_fallback_seconds"], 6.0, places=3)
        empty_summary = summarize_fallback_windows([], 200.0)
        self.assertEqual(empty_summary["fallback_acceptance_rate"], 0.0)
        self.assertEqual(empty_summary["discarded_fallback_seconds"], 0.0)

    def test_load_dotenv_sets_defaults_without_overriding_env(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                "# comment line\n"
                "export TEST_DOTENV_HF_HOME='/tmp/custom_hf'\n"
                "TEST_DOTENV_INLINE=~/cache/hf # trailing comment\n"
                "TEST_DOTENV_EMPTY=\n"
                'TEST_DOTENV_EMPTY_QUOTED=""\n'
                'TEST_DOTENV_EXISTING="from_file"\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"TEST_DOTENV_EXISTING": "from_shell"}, clear=False):
                for k in ("TEST_DOTENV_HF_HOME", "TEST_DOTENV_INLINE", "TEST_DOTENV_EMPTY", "TEST_DOTENV_EMPTY_QUOTED"):
                    os.environ.pop(k, None)
                loaded = load_dotenv(env_path)
                self.assertEqual(loaded["TEST_DOTENV_HF_HOME"], "/tmp/custom_hf")
                self.assertEqual(os.environ["TEST_DOTENV_HF_HOME"], "/tmp/custom_hf")
                self.assertEqual(os.environ["TEST_DOTENV_INLINE"], str(Path("~/cache/hf").expanduser()))
                self.assertNotIn("TEST_DOTENV_EMPTY", os.environ)
                self.assertNotIn("TEST_DOTENV_EMPTY_QUOTED", os.environ)
                self.assertEqual(os.environ["TEST_DOTENV_EXISTING"], "from_shell")


if __name__ == "__main__":
    unittest.main()
