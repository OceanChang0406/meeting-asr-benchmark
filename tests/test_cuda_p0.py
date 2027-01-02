import fnmatch
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path

import yaml

from deploy.cuda.write_provenance import write_container_provenance
from scripts.export_deploy_bundle import collect_bundle_paths, export_deploy_bundle
from src.alignment.aligner import align_words_to_turns
from src.asr.cohere_guard import GuardThresholds
from src.asr.cohere_vllm import (
    DEFAULT_CUDA_CHUNK_BATCH_SIZE,
    _cuda_chunk_telemetry,
    _load_cuda_waveform,
    _normalize_per_row_entries,
    extract_transformers_words,
    load_cohere_transformers_cuda,
    transcribe_cohere_transformers_cuda,
    transformers_revision,
)
from src.eval.provenance import BUNDLE_VERSION_FILE, resolve_git_provenance

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_DOCKERFILE_INSTRUCTIONS = frozenset(
    {"FROM", "ARG", "ENV", "RUN", "COPY", "ADD", "WORKDIR", "CMD", "ENTRYPOINT", "EXPOSE", "LABEL", "USER", "VOLUME"}
)


def _parse_dockerfile_logical_instructions(text: str) -> list[str]:
    """Minimal Dockerfile line-continuation parser validating instruction keywords."""
    logical_lines: list[str] = []
    buf = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if buf and stripped.startswith("#"):
            continue
        if raw.rstrip().endswith("\\"):
            buf += raw.rstrip()[:-1] + " "
            continue
        line = (buf + raw).strip()
        buf = ""
        if line:
            logical_lines.append(line)
    if buf.strip():
        logical_lines.append(buf.strip())

    instructions: list[str] = []
    for line in logical_lines:
        kw = line.split(None, 1)[0].upper()
        if kw not in VALID_DOCKERFILE_INSTRUCTIONS:
            raise ValueError(f"Invalid Dockerfile instruction: {line!r}")
        instructions.append(kw)
    return instructions


def _matches_dockerignore(rel_posix: str, rules: list[str]) -> bool:
    """Evaluate .dockerignore rules in order (including * and ! negations)."""
    ignored = False
    clean_rel = rel_posix.strip("/")
    parts = clean_rel.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for raw in rules:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        pat = (line[1:] if neg else line).strip().strip("/")
        if not pat:
            continue
        matched = False
        if neg:
            matched = fnmatch.fnmatchcase(clean_rel, pat)
        else:
            matched = any(fnmatch.fnmatchcase(pref, pat) for pref in prefixes)
        if matched:
            ignored = not neg
    return ignored


from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class _FakeTensorDict(dict):
    def to(self, *args, **kwargs):
        return self


class TestCudaP0Fixes(unittest.TestCase):
    def test_extract_transformers_words_official_chunks_format(self):
        official = [
            {
                "chunks": [
                    {"text": "測", "timestamp": (0.10, 0.30)},
                    {"text": "試", "timestamp": (0.32, 0.55)},
                    {"text": "無效", "timestamp": (None, 0.70)},
                    {"text": "缺失", "timestamp": None},
                ]
            }
        ]
        words = extract_transformers_words(official)
        self.assertEqual(
            words,
            [
                {"text": "測", "start": 0.1, "end": 0.3},
                {"text": "試", "start": 0.32, "end": 0.55},
            ],
        )
        aligned = align_words_to_turns(
            words,
            [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}],
        )
        self.assertEqual(aligned["turns"][0]["text"], "測試")

    def test_transcribe_cohere_transformers_cuda_calls_official_signature(self):
        fake_torch = SimpleNamespace(inference_mode=MagicMock(return_value=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False)))
        fake_model = MagicMock()
        fake_model.device = "cuda:0"
        fake_model.dtype = "bfloat16"
        fake_model.generate.return_value = SimpleNamespace(
            sequences="SEQ",
            alignment_logits="LOGITS",
        )

        fake_processor = MagicMock()
        fake_processor.apply_transcription_request.return_value = _FakeTensorDict(
            {"input_features": "FEAT", "attention_mask": "MASK", "audio_chunk_index": [0, 0]}
        )
        fake_processor.decode.return_value = ["你好世界"]
        fake_processor.align_word_timestamps.return_value = [
            {
                "chunks": [
                    {"text": "你好", "timestamp": (0.1, 0.4)},
                    {"text": "世界", "timestamp": (0.45, 0.9)},
                ]
            }
        ]

        with patch.dict(sys.modules, {"torch": fake_torch}):
            out = transcribe_cohere_transformers_cuda(
                fake_processor,
                fake_model,
                Path("dummy.wav"),
                transcript_mode="clean",
                language="zh",
            )

        fake_processor.decode.assert_called_once_with(
            "SEQ",
            skip_special_tokens=True,
            audio_chunk_index=[0, 0],
        )
        fake_processor.align_word_timestamps.assert_called_once_with(
            ["你好世界"],
            "LOGITS",
            "MASK",
            language="zh",
            audio_chunk_index=[0, 0],
        )
        self.assertEqual(out["text"], "你好世界")
        self.assertEqual(len(out["words"]), 2)
        self.assertEqual(out["words"][1], {"text": "世界", "start": 0.45, "end": 0.9})

    def test_transformers_revision_falls_back_to_local_snapshot_cache(self):
        model = SimpleNamespace(config=SimpleNamespace(_commit_hash=None, _name_or_path="CohereLabs/cohere-transcribe-2.0"))
        with patch("huggingface_hub.snapshot_download", return_value="/root/.cache/huggingface/hub/models--x/snapshots/" + "E" * 40) as dl:
            rev = transformers_revision(model)
        self.assertEqual(rev, "e" * 40)
        dl.assert_called_once_with("CohereLabs/cohere-transcribe-2.0", local_files_only=True)
        for bad in ("/tmp/my-local-model", "/snapshots/" + "a" * 39, "/snapshots/" + "a" * 41, "/snapshots/" + "g" * 40):
            with patch("huggingface_hub.snapshot_download", return_value=bad):
                self.assertIsNone(transformers_revision(model))
        with patch("huggingface_hub.snapshot_download", side_effect=RuntimeError("offline miss")):
            self.assertIsNone(transformers_revision(model))
        attr_model = SimpleNamespace(name_or_path="CohereLabs/cohere-transcribe-2.0-nano")
        with patch("huggingface_hub.snapshot_download", return_value="/snapshots/" + "b" * 40):
            self.assertEqual(transformers_revision(attr_model), "b" * 40)

    def test_normalize_per_row_entries_and_chunk_telemetry_edge_cases(self):
        self.assertEqual(_normalize_per_row_entries({"chunks": [{"text": "a"}]}, 0), [])
        self.assertEqual(
            _normalize_per_row_entries({"chunks": [{"text": "a"}]}, 3),
            [{"chunks": [{"text": "a"}]}, {"chunks": []}, {"chunks": []}],
        )
        self.assertEqual(
            _normalize_per_row_entries([{"chunks": [1]}, "bad"], 3),
            [{"chunks": [1]}, {"chunks": []}, {"chunks": []}],
        )
        self.assertEqual(
            _normalize_per_row_entries([{"chunks": [1]}, {"chunks": [2]}, {"chunks": [3]}], 2),
            [{"chunks": [1]}, {"chunks": [2]}],
        )
        self.assertEqual(_normalize_per_row_entries(None, 2), [{"chunks": []}, {"chunks": []}])

        # max_new_tokens takes precedence over a smaller default max_length, and sequence eos_token_id works
        model_seq_eos = SimpleNamespace(
            config=SimpleNamespace(eos_token_id=2),
            generation_config=SimpleNamespace(eos_token_id=[2, 99], max_length=20, max_new_tokens=100),
        )
        inputs = {"decoder_input_ids": SimpleNamespace(shape=(2, 4))}
        # Row 0: stopped at EOS 99 (tail len=30 tokens before stopping -> eos_pos=3); Row 1: no EOS and len(tail)=20 < 100
        seqs = [
            [1, 1, 1, 1, 10, 11, 12, 99, 0],
            [1] * 24,
        ]
        tel = _cuda_chunk_telemetry(model_seq_eos, inputs, seqs, 2)
        self.assertEqual((tel[0].generated_tokens, tel[0].token_budget_reached), (3, False))
        self.assertEqual((tel[1].generated_tokens, tel[1].token_budget_reached), (20, False))

        # No EOS ID returns None cleanly
        no_eos_model = SimpleNamespace(config=SimpleNamespace(eos_token_id=None), generation_config=SimpleNamespace())
        self.assertIsNone(_cuda_chunk_telemetry(no_eos_model, {}, [[1, 2]], 1))

    def test_cuda_guard_default_batch_boundary_strips_chunk_index_and_fallbacks(self):
        class _SliceTensor:
            def __init__(self, rows):
                self.rows = rows
                self.shape = (len(rows), len(rows[0])) if rows else (0, 0)

            def __getitem__(self, sl):
                return _SliceTensor(self.rows[sl])

            def sum(self, dim=-1):
                vals = [int(r[0]) for r in self.rows]
                return SimpleNamespace(tolist=lambda: vals)

        class _Batch(dict):
            def to(self, *args, **kwargs):
                return self

        fake_torch = SimpleNamespace(
            inference_mode=MagicMock(return_value=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False))
        )
        seen_batch_sizes: list[int] = []
        seen_aci_flags: list[bool] = []
        fake_model = SimpleNamespace(
            device="cuda:0",
            dtype="bfloat16",
            config=SimpleNamespace(eos_token_id=2),
            generation_config=SimpleNamespace(max_length=512, max_new_tokens=None),
        )

        # Verify default batch size is 16: 17 chunks splits [16, 1] and strips audio_chunk_index in micro-batches
        def fake_apply(audio_input, *, language: str, transcript_mode: str):
            return _Batch(
                {
                    "input_features": _SliceTensor([[1000]] * 17),
                    "attention_mask": _SliceTensor([[1000]] * 17),
                    "decoder_input_ids": _SliceTensor([[1, 2, 3, 4]] * 17),
                    "audio_chunk_index": [(0, i) for i in range(17)],
                }
            )

        def fake_generate(**kwargs):
            seen_aci_flags.append("audio_chunk_index" in kwargs)
            n = kwargs["attention_mask"].shape[0]
            seen_batch_sizes.append(n)
            return SimpleNamespace(sequences=[[1, 1, 1, 1, 10, 2]] * n, alignment_logits=object())

        def fake_align(texts, logits, mask, *, language: str):
            return [
                {
                    "chunks": [{"text": t, "timestamp": (0.2, 0.6)}],
                    "alignment_error": "forced_align_failed" if i == 0 and len(texts) == 16 else None,
                    "unaligned_words": ["x"] if i == 0 and len(texts) == 1 else [],
                }
                for i, t in enumerate(texts)
            ]

        fake_processor = SimpleNamespace(
            feature_extractor=SimpleNamespace(sampling_rate=16000, hop_length=160),
            apply_transcription_request=fake_apply,
            decode=lambda seqs, **kw: ["正常句"] * len(seqs),
            align_word_timestamps=fake_align,
        )
        fake_model.generate = fake_generate

        self.assertEqual(DEFAULT_CUDA_CHUNK_BATCH_SIZE, 16)
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "stereo_170s.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00\x00\x00" * (16000 * 10))
            samples = _load_cuda_waveform(wav_path, 16000)
            self.assertEqual(samples.ndim, 1)

            bad_sr = Path(tmpdir) / "bad_8k.wav"
            with wave.open(str(bad_sr), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                wf.writeframes(b"\x00\x00" * 8000)
            with self.assertRaises(ValueError):
                _load_cuda_waveform(bad_sr, 16000)

            with patch.dict(sys.modules, {"torch": fake_torch}):
                out = transcribe_cohere_transformers_cuda(
                    fake_processor,
                    fake_model,
                    wav_path,
                    transcript_mode="clean",
                    language="zh",
                    cohere_guard=GuardThresholds(),
                )

        self.assertEqual(seen_batch_sizes, [16, 1])
        self.assertEqual(seen_aci_flags, [False, False])
        self.assertEqual(len(out["alignment_fallbacks"]), 2)
        sec = out["cohere_guard"]["seconds"]
        self.assertAlmostEqual(sec["guard_total"], round(sec["rerun_total"] + sec["guard_overhead"], 4), places=4)

    def test_load_cohere_transformers_cuda_prefers_dtype_and_falls_back(self):
        seen_kwargs: list[dict[str, object]] = []

        def fake_from_pretrained(model_id: str, **kwargs: object):
            seen_kwargs.append(dict(kwargs))
            if "dtype" in kwargs and len(seen_kwargs) == 2:
                raise TypeError("unexpected keyword argument 'dtype'")
            return SimpleNamespace(id=model_id, kwargs=kwargs)

        fake_torch = SimpleNamespace(bfloat16="BF16", float16="FP16", float32="FP32")
        fake_tf = SimpleNamespace(
            AutoProcessor=SimpleNamespace(from_pretrained=lambda mid, **kw: f"PROC:{mid}"),
            AutoModelForSpeechSeq2Seq=SimpleNamespace(from_pretrained=fake_from_pretrained),
        )
        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf}):
            proc1, mod1, _ = load_cohere_transformers_cuda("repo/a", local_files_only=True)
            proc2, mod2, _ = load_cohere_transformers_cuda("repo/b", local_files_only=False)
        self.assertEqual(proc1, "PROC:repo/a")
        self.assertEqual(mod1.kwargs["dtype"], "BF16")
        self.assertEqual(proc2, "PROC:repo/b")
        self.assertEqual(mod2.kwargs["torch_dtype"], "BF16")

    def test_transcribe_cohere_transformers_cuda_guard_splits_repeating_chunk_and_accounts_cost(self):
        class _FakeMask:
            def __init__(self, lengths: list[int]) -> None:
                self._lengths = lengths

            def sum(self, dim: int = -1):
                return SimpleNamespace(tolist=lambda: list(self._lengths))

        class _FakeBatch(dict):
            def to(self, *args, **kwargs):
                return self

        calls: list[int] = []
        fake_torch = SimpleNamespace(
            inference_mode=MagicMock(return_value=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False))
        )
        fake_model = SimpleNamespace(
            device="cuda:0",
            dtype="bfloat16",
            config=SimpleNamespace(eos_token_id=2),
            generation_config=SimpleNamespace(max_length=512, max_new_tokens=None),
        )

        def fake_apply(audio_input, *, language: str, transcript_mode: str):
            calls.append(len(audio_input))
            if len(calls) == 1:
                # 1 chunk covering 20s (2000 frames at 10ms)
                return _FakeBatch(
                    {
                        "input_features": "F0",
                        "attention_mask": _FakeMask([2000]),
                        "decoder_input_ids": SimpleNamespace(shape=(1, 4)),
                    }
                )
            # Half reruns: 10s each (1000 frames)
            return _FakeBatch(
                {
                    "input_features": f"F{len(calls)}",
                    "attention_mask": _FakeMask([1000]),
                    "decoder_input_ids": SimpleNamespace(shape=(1, 4)),
                }
            )

        def fake_generate(**kwargs):
            idx = len(calls)
            if idx == 1:
                # No EOS -> length 512 hits max_length budget
                return SimpleNamespace(sequences=[[1] * 512], alignment_logits=f"L{idx}")
            return SimpleNamespace(sequences=[[1, 1, 1, 1, 10, 11, 2]], alignment_logits=f"L{idx}")

        def fake_decode(seqs, *, skip_special_tokens: bool = True, audio_chunk_index=None):
            if len(seqs[0]) == 512:
                return ["停好" * 20]
            return ["左半乾淨"] if len(calls) == 2 else ["右半乾淨"]

        def fake_align(texts, logits, mask, *, language: str):
            text = texts[0]
            if "停好" in text:
                return [{"chunks": [{"text": "停", "timestamp": (0.2, 0.4)}, {"text": "好", "timestamp": (0.4, 0.6)}]}]
            return [{"chunks": [{"text": text[:2], "timestamp": (0.2, 0.6)}, {"text": text[2:], "timestamp": (0.6, 1.0)}]}]

        fake_processor = SimpleNamespace(
            feature_extractor=SimpleNamespace(sampling_rate=16000, hop_length=160),
            apply_transcription_request=fake_apply,
            decode=fake_decode,
            align_word_timestamps=fake_align,
        )
        fake_model.generate = fake_generate

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "loop_20s.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 20))

            with patch.dict(sys.modules, {"torch": fake_torch}):
                out = transcribe_cohere_transformers_cuda(
                    fake_processor,
                    fake_model,
                    wav_path,
                    transcript_mode="clean",
                    language="zh",
                    cohere_guard=GuardThresholds(),
                )

        self.assertEqual(len(calls), 3)
        self.assertEqual(out["text"], "左半乾淨右半乾淨")
        report = out["cohere_guard"]
        self.assertEqual(report["counts"]["triggered"], 1)
        self.assertEqual(report["counts"]["adopted"], 1)
        self.assertEqual(report["counts"]["reverted"], 0)
        self.assertGreater(report["seconds"]["guard_total"], 0.0)
        # Word timestamps shifted by half offsets (0s and 10s)
        self.assertEqual(out["words"][0], {"text": "左半", "start": 0.2, "end": 0.6})
        self.assertEqual(out["words"][2], {"text": "右半", "start": 10.2, "end": 10.6})

    def test_transcribe_cohere_transformers_cuda_guard_keeps_original_when_halves_fail(self):
        class _FakeMask:
            def __init__(self, lengths: list[int]) -> None:
                self._lengths = lengths

            def sum(self, dim: int = -1):
                return SimpleNamespace(tolist=lambda: list(self._lengths))

        class _FakeBatch(dict):
            def to(self, *args, **kwargs):
                return self

        calls: list[int] = []
        fake_torch = SimpleNamespace(
            inference_mode=MagicMock(return_value=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False))
        )
        fake_model = SimpleNamespace(
            device="cuda:0",
            dtype="bfloat16",
            config=SimpleNamespace(eos_token_id=2),
            generation_config=SimpleNamespace(max_length=512, max_new_tokens=None),
        )

        def fake_apply(audio_input, *, language: str, transcript_mode: str):
            calls.append(len(audio_input))
            length = 2000 if len(calls) == 1 else 1000
            return _FakeBatch({"input_features": "F", "attention_mask": _FakeMask([length])})

        fake_model.generate = lambda **kw: SimpleNamespace(sequences=[[1, 1, 2]], alignment_logits="L")
        fake_processor = SimpleNamespace(
            feature_extractor=SimpleNamespace(sampling_rate=16000, hop_length=160),
            apply_transcription_request=fake_apply,
            decode=lambda seqs, **kw: ["停好" * 20],
            align_word_timestamps=lambda texts, logits, mask, *, language: [{"chunks": []}],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "bad_20s.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 20))

            with patch.dict(sys.modules, {"torch": fake_torch}):
                out = transcribe_cohere_transformers_cuda(
                    fake_processor,
                    fake_model,
                    wav_path,
                    transcript_mode="clean",
                    language="zh",
                    cohere_guard=GuardThresholds(),
                )

        self.assertEqual(len(calls), 3)
        self.assertEqual(out["text"], "停好" * 20)
        self.assertEqual(out["cohere_guard"]["counts"]["adopted"], 0)
        self.assertEqual(out["cohere_guard"]["counts"]["reverted"], 1)

    def test_transcribe_cohere_transformers_cuda_guard_rejects_invalid_rerun_timestamps(self):
        class _FakeMask:
            def __init__(self, lengths: list[int]) -> None:
                self._lengths = lengths

            def sum(self, dim: int = -1):
                return SimpleNamespace(tolist=lambda: list(self._lengths))

        class _FakeBatch(dict):
            def to(self, *args, **kwargs):
                return self

        cases = [
            ("valid", 0.6, 1, None),
            ("negative_end", -5.0, 0, "invalid_timestamps"),
            ("nan_end", float("nan"), 0, "invalid_timestamps"),
            ("reversed_end", 0.01, 0, "invalid_timestamps"),
            ("none_end", None, 0, "invalid_words"),
            ("pos_inf_end", float("inf"), 0, "invalid_timestamps"),
            ("neg_inf_end", float("-inf"), 0, "invalid_timestamps"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "loop_ts_20s.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 20))

            for label, bad_end, expected_adopted, expected_failure in cases:
                with self.subTest(case=label):
                    calls: list[int] = []
                    fake_torch = SimpleNamespace(
                        inference_mode=MagicMock(
                            return_value=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False)
                        )
                    )
                    fake_model = SimpleNamespace(
                        device="cuda:0",
                        dtype="bfloat16",
                        config=SimpleNamespace(eos_token_id=2),
                        generation_config=SimpleNamespace(max_length=512, max_new_tokens=None),
                    )

                    def fake_apply(audio_input, *, language: str, transcript_mode: str):
                        calls.append(len(audio_input))
                        length = 2000 if len(calls) == 1 else 1000
                        return _FakeBatch(
                            {
                                "input_features": f"F{len(calls)}",
                                "attention_mask": _FakeMask([length]),
                                "decoder_input_ids": SimpleNamespace(shape=(1, 4)),
                            }
                        )

                    def fake_generate(**kwargs):
                        if len(calls) == 1:
                            return SimpleNamespace(sequences=[[1] * 512], alignment_logits="L1")
                        return SimpleNamespace(sequences=[[1, 1, 1, 1, 10, 11, 2]], alignment_logits="L2")

                    def fake_decode(seqs, *, skip_special_tokens: bool = True, audio_chunk_index=None):
                        if len(seqs[0]) == 512:
                            return ["停好" * 20]
                        return ["左半乾淨"] if len(calls) == 2 else ["右半乾淨"]

                    def fake_align(texts, logits, mask, *, language: str):
                        text = texts[0]
                        if "停好" in text:
                            return [
                                {
                                    "chunks": [
                                        {"text": "停", "timestamp": (0.2, 0.4)},
                                        {"text": "好", "timestamp": (0.4, 0.6)},
                                    ]
                                }
                            ]
                        return [
                            {
                                "chunks": [
                                    {"text": text[:2], "timestamp": (0.2, bad_end)},
                                    {"text": text[2:], "timestamp": (0.6, 1.0)},
                                ]
                            }
                        ]

                    fake_processor = SimpleNamespace(
                        feature_extractor=SimpleNamespace(sampling_rate=16000, hop_length=160),
                        apply_transcription_request=fake_apply,
                        decode=fake_decode,
                        align_word_timestamps=fake_align,
                    )
                    fake_model.generate = fake_generate

                    with patch.dict(sys.modules, {"torch": fake_torch}):
                        out = transcribe_cohere_transformers_cuda(
                            fake_processor,
                            fake_model,
                            wav_path,
                            transcript_mode="clean",
                            language="zh",
                            cohere_guard=GuardThresholds(),
                        )

                    report = out["cohere_guard"]
                    self.assertEqual(report["counts"]["adopted"], expected_adopted)
                    if expected_adopted == 1:
                        self.assertEqual(out["text"], "左半乾淨右半乾淨")
                        self.assertEqual(report["counts"]["reverted"], 0)
                        self.assertEqual(
                            [(w["start"], w["end"]) for w in out["words"]],
                            [(0.2, 0.6), (0.6, 1.0), (10.2, 10.6), (10.6, 11.0)],
                        )
                    else:
                        self.assertEqual(out["text"], "停好" * 20)
                        self.assertEqual(report["counts"]["reverted"], 1)
                        self.assertEqual(
                            [(w["start"], w["end"]) for w in out["words"]],
                            [(0.2, 0.4), (0.4, 0.6)],
                        )
                        self.assertIn(expected_failure, report["windows"][0]["failures"])
                        self.assertGreaterEqual(report["seconds"]["rerun_discarded"], 0.0)
                        self.assertEqual(report["seconds"]["rerun_adopted"], 0.0)
                        self.assertEqual(report["seconds"]["rerun_discarded"], report["seconds"]["rerun_total"])

    def test_transcribe_cohere_transformers_cuda_micro_batches_long_audio_without_guard(self):
        class _SliceTensor:
            def __init__(self, rows):
                self.rows = rows
                self.shape = (len(rows),) + ((len(rows[0]),) if rows and isinstance(rows[0], list) else ())

            def __getitem__(self, sl):
                return _SliceTensor(self.rows[sl])

            def sum(self, dim=-1):
                vals = [int(r[0]) for r in self.rows]
                return SimpleNamespace(tolist=lambda: vals)

        class _Batch(dict):
            def to(self, *args, **kwargs):
                return self

        fake_torch = SimpleNamespace(
            inference_mode=MagicMock(return_value=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False))
        )
        batch_sizes: list[int] = []
        fake_model = SimpleNamespace(device="cuda:0", dtype="bfloat16")

        def fake_generate(**kwargs):
            rows = kwargs["attention_mask"].shape[0]
            batch_sizes.append(rows)
            idx_start = sum(batch_sizes[:-1])
            seqs = [[idx_start + i] for i in range(rows)]
            return SimpleNamespace(sequences=seqs, alignment_logits=seqs)

        labels = ["零", "壹", "貳", "參", "肆"]
        fake_processor = SimpleNamespace(
            feature_extractor=SimpleNamespace(sampling_rate=16000, hop_length=160),
            apply_transcription_request=lambda audio_in, **kw: _Batch(
                {
                    # 5 chunks, 1000 frames (10s) each
                    "input_features": _SliceTensor([[1000], [1000], [1000], [1000], [1000]]),
                    "attention_mask": _SliceTensor([[1000], [1000], [1000], [1000], [1000]]),
                    "audio_chunk_index": [(0, i) for i in range(5)],
                }
            ),
            decode=lambda seqs, **kw: [labels[s[0]] for s in seqs],
            align_word_timestamps=lambda texts, logits, mask, *, language: [
                {"chunks": [{"text": t, "timestamp": (0.5, 1.0)}]} for t in texts
            ],
        )
        fake_model.generate = fake_generate

        with patch.dict(sys.modules, {"torch": fake_torch}):
            out = transcribe_cohere_transformers_cuda(
                fake_processor,
                fake_model,
                Path("long_50s.wav"),
                transcript_mode="clean",
                language="zh",
                max_chunks_per_batch=2,
            )

        self.assertEqual(batch_sizes, [2, 2, 1])
        self.assertEqual(out["text"], "零壹貳參肆")
        self.assertEqual(
            out["words"],
            [
                {"text": "零", "start": 0.5, "end": 1.0},
                {"text": "壹", "start": 10.5, "end": 11.0},
                {"text": "貳", "start": 20.5, "end": 21.0},
                {"text": "參", "start": 30.5, "end": 31.0},
                {"text": "肆", "start": 40.5, "end": 41.0},
            ],
        )

    def test_transcribe_cohere_transformers_cuda_micro_batches_long_audio_with_guard(self):
        class _SliceTensor:
            def __init__(self, rows):
                self.rows = rows
                self.shape = (len(rows), len(rows[0])) if rows else (0, 0)

            def __getitem__(self, sl):
                return _SliceTensor(self.rows[sl])

            def sum(self, dim=-1):
                vals = [int(r[0]) for r in self.rows]
                return SimpleNamespace(tolist=lambda: vals)

        class _Batch(dict):
            def to(self, *args, **kwargs):
                return self

        fake_torch = SimpleNamespace(
            inference_mode=MagicMock(return_value=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False))
        )
        generate_batch_sizes: list[int] = []
        apply_calls: list[int] = []
        fake_model = SimpleNamespace(
            device="cuda:0",
            dtype="bfloat16",
            config=SimpleNamespace(eos_token_id=2),
            generation_config=SimpleNamespace(max_length=512, max_new_tokens=None),
        )

        def fake_apply(audio_input, *, language: str, transcript_mode: str):
            apply_calls.append(len(audio_input))
            if len(apply_calls) == 1:
                # 4 chunks of 20s each = 80s (2000 frames per chunk)
                return _Batch(
                    {
                        "input_features": _SliceTensor([[2000], [2000], [2000], [2000]]),
                        "attention_mask": _SliceTensor([[2000], [2000], [2000], [2000]]),
                        "decoder_input_ids": _SliceTensor([[1, 2, 3, 4]] * 4),
                        "audio_chunk_index": [(0, i) for i in range(4)],
                    }
                )
            # Half reruns for chunk 2 (10s each = 1000 frames)
            return _Batch(
                {
                    "input_features": _SliceTensor([[1000]]),
                    "attention_mask": _SliceTensor([[1000]]),
                    "decoder_input_ids": _SliceTensor([[1, 2, 3, 4]]),
                }
            )

        def fake_generate(**kwargs):
            rows = kwargs["attention_mask"].shape[0]
            generate_batch_sizes.append(rows)
            b_idx = len(generate_batch_sizes)
            if b_idx == 1:
                seqs = [[1, 1, 1, 1, 10, 2], [1, 1, 1, 1, 11, 2]]
            elif b_idx == 2:
                # Chunk 2 hits max_length=512 (no EOS)
                seqs = [[1] * 512, [1, 1, 1, 1, 13, 2]]
            elif b_idx == 3:
                seqs = [[1, 1, 1, 1, 20, 2]]
            else:
                seqs = [[1, 1, 1, 1, 21, 2]]
            return SimpleNamespace(sequences=seqs, alignment_logits=seqs)

        def fake_decode(seqs, **kwargs):
            out = []
            for s in seqs:
                if len(s) == 512:
                    out.append("停好" * 20)
                else:
                    tok = s[4]
                    out.append({10: "甲塊", 11: "乙塊", 13: "丁塊", 20: "丙左", 21: "丙右"}[tok])
            return out

        def fake_align(texts, logits, mask, *, language: str):
            return [{"chunks": [{"text": t, "timestamp": (0.2, 0.8)}]} for t in texts]

        fake_processor = SimpleNamespace(
            feature_extractor=SimpleNamespace(sampling_rate=16000, hop_length=160),
            apply_transcription_request=fake_apply,
            decode=fake_decode,
            align_word_timestamps=fake_align,
        )
        fake_model.generate = fake_generate

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "mb_80s.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 80))

            with patch.dict(sys.modules, {"torch": fake_torch}):
                out = transcribe_cohere_transformers_cuda(
                    fake_processor,
                    fake_model,
                    wav_path,
                    transcript_mode="clean",
                    language="zh",
                    cohere_guard=GuardThresholds(),
                    max_chunks_per_batch=2,
                )

        # First pass batched [2, 2], then 2 half reruns of 1 row each -> [2, 2, 1, 1]
        self.assertEqual(generate_batch_sizes, [2, 2, 1, 1])
        self.assertEqual(out["text"], "甲塊乙塊丙左丙右丁塊")
        self.assertEqual(out["cohere_guard"]["chunks"]["count"], 4)
        self.assertEqual(out["cohere_guard"]["counts"]["triggered"], 1)
        self.assertEqual(out["cohere_guard"]["counts"]["adopted"], 1)
        self.assertEqual(
            out["words"],
            [
                {"text": "甲塊", "start": 0.2, "end": 0.8},
                {"text": "乙塊", "start": 20.2, "end": 20.8},
                {"text": "丙左", "start": 40.2, "end": 40.8},
                {"text": "丙右", "start": 50.2, "end": 50.8},
                {"text": "丁塊", "start": 60.2, "end": 60.8},
            ],
        )

    def test_dockerignore_and_dockerfile_isolation(self):
        ignore_rules = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        self.assertEqual(ignore_rules[0].strip(), "*")

        # Synthetic broken multiline RUN must be rejected by strict parser
        with self.assertRaises(ValueError):
            _parse_dockerfile_logical_instructions("FROM ubuntu:22.04\nRUN python -c '\nimport json\n'\n")

        dockerfile = (REPO_ROOT / "deploy/cuda/Dockerfile").read_text(encoding="utf-8")
        parsed_instructions = _parse_dockerfile_logical_instructions(dockerfile)
        self.assertIn("FROM", parsed_instructions)
        self.assertNotIn("COPY . /app", dockerfile)
        self.assertIn("COPY src /app/src", dockerfile)
        self.assertIn("COPY docs /app/docs", dockerfile)
        self.assertIn("COPY data/public/aishell4/manifest.json /app/data/public/aishell4/manifest.json", dockerfile)
        self.assertIn(".env.example", dockerfile)
        self.assertIn(".bundle_version.jso[n]", dockerfile)
        self.assertIn("deploy/cuda/write_provenance.py", dockerfile)
        self.assertIn('ARG GIT_COMMIT=""', dockerfile)
        self.assertIn('"senko @ git+https://github.com/narcotic-sh/senko.git"', dockerfile)
        self.assertIn("nvidia/cuda:13.2.", dockerfile)
        self.assertNotIn("senko[nvidia]", dockerfile)
        for required in (
            "build-essential", "--no-upgrade", "--constraint", "torch==2.15.0",
            "huggingface-hub==2.7.0", 'import senko', "from senko.vad_local_pyannote import LocalSegmentationVADCuda",
            "(torch.version.cuda or '').startswith('13.')",
        ):
            self.assertIn(required, dockerfile)
        self.assertIn('CMD ["python", "deploy/cuda/check_env.py"]', dockerfile)
        self.assertNotIn("ENTRYPOINT", dockerfile)

        # Every approved tracked file + .bundle_version.json must pass .dockerignore allowlist
        approved_paths = [p.relative_to(REPO_ROOT).as_posix() for p in collect_bundle_paths(REPO_ROOT)]
        approved_paths.append(BUNDLE_VERSION_FILE)
        for rel in approved_paths:
            self.assertFalse(
                _matches_dockerignore(rel, ignore_rules),
                msg=f"Approved path unexpectedly ignored by .dockerignore: {rel}",
            )

        # Untracked, nested, generic-named, and sensitive counterexamples must all be excluded
        for blocked in (
            "scripts/private-notes.txt",
            "scripts/.env",
            "scripts/cache/local.wav",
            "configs/dev.yaml",
            "src/asr/untracked.py",
            ".agent/status.md",
            ".git/HEAD",
            ".env",
            ".env.local",
            "data/audio/internal.wav",
        ):
            self.assertTrue(
                _matches_dockerignore(blocked, ignore_rules),
                msg=f"Unapproved path was NOT ignored by .dockerignore: {blocked}",
            )

        # Verify every non-optional Dockerfile COPY source exists in both REPO_ROOT and extracted bundle
        copy_sources: list[str] = []
        for raw_line in dockerfile.splitlines():
            line = raw_line.strip()
            if not line.startswith("COPY ") or "--from=" in line:
                continue
            tokens = line.split()[1:-1]
            for tok in tokens:
                if tok == ".bundle_version.jso[n]":
                    continue
                copy_sources.append(tok)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_tgz = Path(tmpdir) / "ctx_bundle.tar.gz"
            export_deploy_bundle(out_tgz, repo_root=REPO_ROOT)
            extract_dir = Path(tmpdir) / "extracted"
            extract_dir.mkdir()
            with tarfile.open(out_tgz, "r:gz") as tf:
                tf.extractall(extract_dir, filter="data")
            bundle_root = extract_dir / "ASR"
            self.assertTrue((bundle_root / ".bundle_version.json").is_file())
            for src_rel in copy_sources:
                self.assertTrue((REPO_ROOT / src_rel).exists(), msg=f"Missing in checkout: {src_rel}")
                self.assertTrue((bundle_root / src_rel).exists(), msg=f"Missing in bundle: {src_rel}")

    def test_write_container_provenance_three_modes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) Extracted bundle metadata already present -> preserved even if build args passed
            app_bundle = Path(tmpdir) / "app_bundle"
            app_bundle.mkdir()
            (app_bundle / BUNDLE_VERSION_FILE).write_text(
                json.dumps({"git_commit": "1" * 40, "git_dirty": False}),
                encoding="utf-8",
            )
            wrote1 = write_container_provenance(app_bundle, git_commit="2" * 40, git_dirty="true")
            self.assertFalse(wrote1)
            self.assertEqual(resolve_git_provenance(app_bundle), ("1" * 40, False))

            # 2) Build args only -> writes .bundle_version.json with exact commit and dirty flag
            app_args = Path(tmpdir) / "app_args"
            app_args.mkdir()
            wrote2 = write_container_provenance(app_args, git_commit="a" * 40, git_dirty="true")
            self.assertTrue(wrote2)
            self.assertEqual(resolve_git_provenance(app_args), ("a" * 40, True))

            # 3) No bundle metadata and empty build args -> does not forge SHA
            app_empty = Path(tmpdir) / "app_empty"
            app_empty.mkdir()
            wrote3 = write_container_provenance(app_empty, git_commit="", git_dirty="")
            self.assertFalse(wrote3)
            self.assertFalse((app_empty / BUNDLE_VERSION_FILE).exists())
            self.assertEqual(resolve_git_provenance(app_empty), (None, None))

    def test_export_deploy_bundle_excludes_private_data_and_sanitizes_tar_headers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_tgz = Path(tmpdir) / "bundle.tar.gz"
            stats = export_deploy_bundle(out_tgz, repo_root=REPO_ROOT)
            self.assertGreater(stats["file_count"], 10)
            with tarfile.open(out_tgz, "r:gz") as tf:
                names = tf.getnames()
                for member in tf.getmembers():
                    self.assertEqual(member.uid, 0)
                    self.assertEqual(member.gid, 0)
                    self.assertEqual(member.uname, "")
                    self.assertEqual(member.gname, "")
            self.assertIn("ASR/src/asr/cohere_vllm.py", names)
            self.assertIn("ASR/scripts/gpu_benchmark.py", names)
            self.assertIn("ASR/data/public/aishell4/manifest.json", names)
            self.assertIn("ASR/.env.example", names)
            self.assertIn("ASR/.bundle_version.json", names)
            for name in names:
                self.assertNotIn("data/audio/", name)
                self.assertNotIn("data/ground_truth/", name)
                self.assertNotIn("data/results/", name)
                self.assertNotIn(".venv/", name)
                self.assertNotIn(".git/", name)
                self.assertNotIn(".agent/", name)
                if name != "ASR/.env.example":
                    self.assertNotIn(".env", name)

            # Non-Git directory must fail closed
            non_git = Path(tmpdir) / "non_git"
            non_git.mkdir()
            with self.assertRaises(RuntimeError):
                export_deploy_bundle(Path(tmpdir) / "should_fail.tar.gz", repo_root=non_git)

            # Verify tracked-intersection allowlist, untracked/private/symlink exclusion, and dirty flag
            fake_repo = Path(tmpdir) / "fake_repo"
            (fake_repo / "src").mkdir(parents=True)
            (fake_repo / "scripts").mkdir(parents=True)
            (fake_repo / "data/audio").mkdir(parents=True)
            (fake_repo / "data/public/aishell4").mkdir(parents=True)
            (fake_repo / ".agent").mkdir(parents=True)
            (fake_repo / "ext_target").mkdir(parents=True)
            (fake_repo / "ext_target/ok.py").write_text("y = 2\n", encoding="utf-8")
            (fake_repo / "README.md").write_text("demo\n", encoding="utf-8")
            (fake_repo / ".env.example").write_text("HF_HUB_DISABLE_TELEMETRY=1\n", encoding="utf-8")
            (fake_repo / "src/mod.py").write_text("x = 1\n", encoding="utf-8")
            (fake_repo / "src/secret.env").write_text("TOKEN=1\n", encoding="utf-8")
            (fake_repo / "data/public/aishell4/manifest.json").write_text("{}\n", encoding="utf-8")
            (fake_repo / "src/link_file.py").symlink_to(fake_repo / "README.md")
            # Untracked sensitive/private counterexamples
            (fake_repo / "scripts/private-notes.txt").write_text("internal note\n", encoding="utf-8")
            (fake_repo / ".env").write_text("HF_TOKEN=secret\n", encoding="utf-8")
            (fake_repo / ".env.local").write_text("LOCAL=1\n", encoding="utf-8")
            (fake_repo / ".agent/status.md").write_text("handoff\n", encoding="utf-8")
            (fake_repo / "data/audio/internal.wav").write_bytes(b"RIFF")

            subprocess.run(["git", "init"], cwd=str(fake_repo), capture_output=True, check=True)
            # Track a symlinked parent dir via index entry (simulate parent symlink dir on disk)
            (fake_repo / "src/real_sub").mkdir()
            (fake_repo / "src/real_sub/in_sub.py").write_text("z = 3\n", encoding="utf-8")
            subprocess.run(
                [
                    "git",
                    "add",
                    "README.md",
                    ".env.example",
                    "src/mod.py",
                    "src/secret.env",
                    "src/link_file.py",
                    "src/real_sub/in_sub.py",
                    "data/public/aishell4/manifest.json",
                ],
                cwd=str(fake_repo),
                capture_output=True,
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.com",
                    "commit",
                    "-m",
                    "init",
                ],
                cwd=str(fake_repo),
                capture_output=True,
                check=True,
            )
            # Replace src/real_sub with a symlink after commit to test parent-dir symlink rejection
            (fake_repo / "src/real_sub/in_sub.py").unlink()
            (fake_repo / "src/real_sub").rmdir()
            (fake_repo / "src/real_sub").symlink_to(fake_repo / "ext_target")

            fake_tgz = Path(tmpdir) / "fake_bundle.tar.gz"
            fake_stats = export_deploy_bundle(fake_tgz, repo_root=fake_repo)
            self.assertTrue(fake_stats["git_dirty"])
            with tarfile.open(fake_tgz, "r:gz") as tf:
                fake_names = tf.getnames()
                meta = json.loads(tf.extractfile("ASR/.bundle_version.json").read().decode("utf-8"))
            self.assertIn("ASR/src/mod.py", fake_names)
            self.assertIn("ASR/.env.example", fake_names)
            self.assertNotIn("ASR/scripts/private-notes.txt", fake_names)
            self.assertNotIn("ASR/.env", fake_names)
            self.assertNotIn("ASR/.env.local", fake_names)
            self.assertNotIn("ASR/.agent/status.md", fake_names)
            self.assertNotIn("ASR/src/link_file.py", fake_names)
            self.assertNotIn("ASR/src/real_sub/in_sub.py", fake_names)
            self.assertNotIn("ASR/src/secret.env", fake_names)
            self.assertNotIn("ASR/data/audio/internal.wav", fake_names)
            self.assertRegex(meta["git_commit"], r"^[0-9a-f]{40}$")

    def test_colab_notebook_has_loader_cell(self):
        nb = json.loads((REPO_ROOT / "deploy/cuda/colab_l4_benchmark.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("asr_deploy_bundle.tar.gz", joined)
        self.assertIn("ASR_REPO_URL", joined)
        self.assertIn("if not uploaded:", joined)

    def test_colab_notebook_quotes_version_specs_and_fails_fast(self):
        nb = json.loads((REPO_ROOT / "deploy/cuda/colab_l4_benchmark.ipynb").read_text(encoding="utf-8"))
        code_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
        joined = "\n".join(code_cells)
        self.assertNotIn("senko[nvidia]", joined)
        self.assertIn('"accelerate>=1.0"', joined)
        self.assertIn('"pyannote-audio>=4.0"', joined)
        self.assertIn('"senko @ git+https://github.com/narcotic-sh/senko.git"', joined)
        self.assertIn("deploy/cuda/check_env.py --require-cuda --out /content/env_check.json", joined)
        self.assertLess(
            joined.index("deploy/cuda/check_env.py --require-cuda"),
            joined.index("scripts/prepare_aishell4.py"),
        )
        self.assertLess(
            joined.index("deploy/cuda/check_env.py --require-cuda"),
            joined.index("scripts/gpu_benchmark.py"),
        )
        cuda_readme = (REPO_ROOT / "deploy/cuda/README.md").read_text(encoding="utf-8")
        self.assertIn('"senko @ git+https://github.com/narcotic-sh/senko.git"', cuda_readme)

        # Ensure no unquoted >= or <= appears inside any pip install command in deploy/
        import re

        sources_to_check: list[tuple[str, str]] = [("colab_l4_benchmark.ipynb", joined)]
        for path in sorted((REPO_ROOT / "deploy").rglob("*")):
            if path.is_file() and (path.suffix in {".sh", ".py"} or path.name == "Dockerfile"):
                sources_to_check.append((str(path.relative_to(REPO_ROOT)), path.read_text(encoding="utf-8")))

        for label, text in sources_to_check:
            for line in text.splitlines():
                if "pip install" in line:
                    stripped = re.sub(r'"[^"]*"|\'[^\']*\'', "", line)
                    self.assertNotRegex(
                        stripped,
                        r"[<>]=",
                        msg=f"Unquoted version operator in {label}: {line}",
                    )

        bash_cells = [src for src in code_cells if src.lstrip().startswith("%%bash")]
        self.assertGreaterEqual(len(bash_cells), 4)
        for src in bash_cells:
            self.assertIn("set -euo pipefail", src)

    def test_ci_workflow_checks_each_shell_script_individually_and_propagates_failure(self):
        ci_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        ci_data = yaml.safe_load(ci_text)
        steps = ci_data["jobs"]["unit-tests"]["steps"]
        shell_run = "\n".join(s.get("run", "") for s in steps if isinstance(s, dict))
        self.assertNotIn("bash -n deploy/cuda/run_gputw_benchmark.sh deploy/cuda/start_vllm_cohere.sh", shell_run)
        self.assertIn('for sh_script in deploy/cuda/run_gputw_benchmark.sh deploy/cuda/start_vllm_cohere.sh', shell_run)
        self.assertIn('bash -n "$sh_script"', shell_run)

        with tempfile.TemporaryDirectory() as tmpdir:
            s1 = Path(tmpdir) / "run_gputw_benchmark.sh"
            s2 = Path(tmpdir) / "start_vllm_cohere.sh"
            s1.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
            s2.write_text("#!/usr/bin/env bash\nif then\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    "bash",
                    "-c",
                    f'set -euo pipefail; for s in "{s1}" "{s2}"; do bash -n "$s"; done',
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)


FAKE_COLAB_PYTHON = r"""#!/usr/bin/env bash
# Shadow of the Colab interpreter: records each call (tab-separated, so quoted arguments stay whole) and
# answers the way the real scripts would. Loads nothing. With REAL_PY set, the script a cell feeds on stdin
# and the slice verifier run for real.
{ printf 'python'; printf '\t%s' "$@"; printf '\n'; } >> "$CALL_LOG"
if [[ -n "${REAL_PY:-}" && "$1" == "-" ]]; then
  exec "$REAL_PY" -B - "${@:2}"
fi
case " $* " in
  *"/gpu_benchmark.py "*)
    out="" backend="" audio="" prev=""
    for arg in "$@"; do
      case "$prev" in --out) out="$arg";; --backend) backend="$arg";; --audio) audio="$arg";; esac
      prev="$arg"
    done
    group="$(basename "$(dirname "$out")")"
    if [[ -n "${FAIL_GROUP:-}" && "$group" == "$FAIL_GROUP" ]]; then
      echo "simulated failure for $group" >&2
      exit 3
    fi
    mkdir -p "$(dirname "$out")"
    # What the real CLI leaves behind: summary.json (with CUDA devices, real effective_config & provenance) and one scorable prediction per measured run
    "${REAL_PY:-python3}" - "$out" "$backend" "$audio" "$@" <<'INNER'
import hashlib, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path.cwd()))
from scripts.gpu_benchmark import expected_config_for_argv
out = pathlib.Path(sys.argv[1])
backend = sys.argv[2]
audio_path = pathlib.Path(sys.argv[3])
cli_argv = sys.argv[5:]
eff_cfg, cfg_sha = expected_config_for_argv(cli_argv)
audio_sha = hashlib.sha256(audio_path.read_bytes()).hexdigest() if audio_path.is_file() else "1" * 64
runs = []
for n in (1, 2, 3):
    pred_name = f"summary.run{n}.json"
    (out.parent / pred_name).write_text(json.dumps({
        "backend": backend,
        "audio": audio_path.name,
        "measured_run": n,
        "text": "測試",
        "turns": [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "測試"}],
        "segments": [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "測試"}],
    }))
    runs.append({"run": n, "prediction_file": pred_name})
out.write_text(json.dumps({
    "backend": backend,
    "audio": audio_path.name,
    "warm_inference": {"per_run": runs},
    "devices": {
        "asr_parameter_devices": ["cuda:0"],
        "senko_device_requested": "cuda",
        "senko_device_used": "cuda",
        "senko_device_actual": "cuda",
    },
    "provenance": {
        "audio_sha256": audio_sha,
        "effective_config": eff_cfg,
        "config_sha256": cfg_sha,
    },
}))
INNER
    ;;
  *"/check_env.py "*)
    if [[ "${GATE_FAIL:-0}" == "1" ]]; then echo "simulated gate failure" >&2; exit 1; fi
    ;;
  *"--verify-only"*)
    if [[ -n "${REAL_PY:-}" ]]; then exec "$REAL_PY" -B scripts/prepare_aishell4.py "${@:2}"; fi
    if [[ "${VERIFY_FAIL:-0}" == "1" ]]; then echo "MISMATCH: simulated" >&2; exit 1; fi
    ;;
esac
exit 0
"""

SLICES = ("smoke_45s", "short_4m", "overlap_3m")
NOTEBOOK_GROUPS = [
    ("cohere-nano-cuda-senko", "smoke_45s"),
    ("cohere-2b-cuda-senko", "smoke_45s"),
    ("cohere-nano-cuda-senko", "short_4m"),
    ("cohere-2b-cuda-senko", "short_4m"),
    ("cohere-nano-cuda-senko", "overlap_3m"),
    ("cohere-2b-cuda-senko", "overlap_3m"),
]
GROUP_DIRS = [f"{backend.removeprefix('cohere-')}_{slice_name}" for backend, slice_name in NOTEBOOK_GROUPS]


def _write_slice(data: Path, name: str) -> dict:
    """One second of silence and a matching GT payload under <repo>/data/public/aishell4, as prepare_aishell4.py
    records them; returns the manifest entry."""
    from scripts.prepare_aishell4 import sha256_file
    from src.eval.aishell4 import build_aishell4_gt_payload

    (data / "audio").mkdir(parents=True, exist_ok=True)
    (data / "gt").mkdir(parents=True, exist_ok=True)
    wav = data / "audio" / f"{name}.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)
    gt = data / "gt" / f"{name}_gt.json"
    gt.write_text(
        json.dumps(
            build_aishell4_gt_payload(
                slice_name=name,
                audio_filename=wav.name,
                duration=1.0,
                turns=[{"start": 0.0, "end": 1.0, "speaker": "001-M", "text": "測試"}],
                session_ids=["SYNTHETIC"],
                channel=0,
                window_start=0.0,
                window_end=1.0,
                synthetic_concat=False,
                purpose="unit_test",
                source_urls={},
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "slice_name": name,
        "wav_relpath": f"data/public/aishell4/audio/{wav.name}",
        "wav_sha256": sha256_file(wav),
        "gt_relpath": f"data/public/aishell4/gt/{gt.name}",
        "gt_sha256": sha256_file(gt),
        "audio_seconds": 1.0,
    }


def _notebook_cell(step_prefix: str) -> str:
    """Source of the code cell that names its step in its first three lines (after %%bash and set -euo pipefail)."""
    nb = json.loads((REPO_ROOT / "deploy/cuda/colab_l4_benchmark.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    matches = [src for src in cells if any(line.startswith(step_prefix) for line in src.splitlines()[:3])]
    assert len(matches) == 1, (step_prefix, len(matches))
    return matches[0]


def _bash_body(step_prefix: str) -> str:
    src = _notebook_cell(step_prefix)
    assert src.startswith("%%bash\n"), src[:40]
    return src.split("\n", 1)[1]


class TestColabNotebookOfflineFlow(unittest.TestCase):
    """Shadow-runs the notebook cells with a recording stand-in for `python`; nothing is installed or downloaded."""

    def _run_bash_cell(self, step_prefix: str, sandbox: Path, **env: str) -> tuple[subprocess.CompletedProcess, list[list[str]]]:
        bin_dir = sandbox / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        (sandbox / "content").mkdir(parents=True, exist_ok=True)  # exists on Colab before any cell runs
        (bin_dir / "python").write_text(FAKE_COLAB_PYTHON, encoding="utf-8")
        (bin_dir / "python").chmod(0o755)
        call_log = sandbox / "calls.log"
        logged_before = call_log.stat().st_size if call_log.exists() else 0
        proc = subprocess.run(
            ["bash", "-c", _bash_body(step_prefix).replace("/content", str(sandbox / "content"))],
            cwd=str(sandbox / "work"),
            env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(sandbox), "CALL_LOG": str(call_log), **env},
            capture_output=True,
            text=True,
            check=False,
        )
        with call_log.open(encoding="utf-8") as fh:  # only the calls this run added
            fh.seek(logged_before)
            calls = [line.rstrip("\n").split("\t") for line in fh]
        return proc, calls

    @staticmethod
    def _groups_run(calls: list[list[str]]) -> list[tuple[str, str]]:
        return [
            (call[call.index("--backend") + 1], Path(call[call.index("--audio") + 1]).stem)
            for call in calls
            if "scripts/gpu_benchmark.py" in call
        ]

    @staticmethod
    def _gate_calls(calls: list[list[str]]) -> list[list[str]]:
        return [call for call in calls if "deploy/cuda/check_env.py" in call]

    @staticmethod
    def _step4_sandbox(sandbox: Path, *, with_data: bool = True) -> dict[str, str]:
        """A stand-in for /content/ASR: the repo's scripts, src and deploy, the published manifest, and unless
        with_data is off the three synthetic slices where Step 3 leaves them. Returns the environment that
        lets the stand-in interpreter run the cell's own checks."""
        repo = sandbox / "work"
        shutil.copytree(REPO_ROOT / "scripts", repo / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        for folder in ("src", "deploy", "configs"):
            (repo / folder).symlink_to(REPO_ROOT / folder)
        data = repo / "data" / "public" / "aishell4"
        entries = [_write_slice(data, name) for name in SLICES]
        (data / "manifest.json").write_text(json.dumps({"slices": entries}), encoding="utf-8")
        if not with_data:  # the bundle ships the manifest; without Step 3 the slices themselves are missing
            shutil.rmtree(data / "audio")
            shutil.rmtree(data / "gt")
        return {"REAL_PY": sys.executable}

    def test_step4_runs_six_groups_in_order_pauses_per_slice_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            env = self._step4_sandbox(sandbox)
            results = sandbox / "content" / "p003b"

            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Slice 'smoke_45s' finished. Review it with Step 5, then create", proc.stdout)
            self.assertEqual(self._groups_run(calls), NOTEBOOK_GROUPS[:2])
            self.assertEqual(
                self._gate_calls(calls),
                [[
                    "python", "deploy/cuda/check_env.py", "--require-cuda", "--out",
                    f"{sandbox}/content/env_check.json", "--require-gpu", "NVIDIA L4",
                ]],
            )
            # The L4 check, then the three slices against the manifest shipped in the bundle, before any group
            self.assertEqual(
                calls[1],
                [
                    "python", "scripts/prepare_aishell4.py", "--verify-only",
                    "--manifest", "data/public/aishell4/manifest.json",
                    "--slices", "smoke_45s", "short_4m", "overlap_3m",
                ],
            )
            self.assertIn("Verified 3 slice(s) against data/public/aishell4/manifest.json", proc.stdout)
            first = next(call for call in calls if "scripts/gpu_benchmark.py" in call)
            self.assertEqual(
                first,
                [
                    "python", "scripts/gpu_benchmark.py",
                    "--config", "configs/cuda_default.yaml", "--allow-online",
                    "--backend", "cohere-nano-cuda-senko",
                    "--audio", "data/public/aishell4/audio/smoke_45s.wav",
                    "--gt", "data/public/aishell4/gt/smoke_45s_gt.json",
                    "--warmup-runs", "1", "--measure-runs", "3", "--save-predictions",
                    "--out", str(results / GROUP_DIRS[0] / "summary.json"),
                ],
            )
            for group in GROUP_DIRS[:2]:
                self.assertTrue((results / group / "summary.json").is_file())
                self.assertTrue((results / group / "run.log").is_file())

            (results / "continue_after_smoke_45s").touch()
            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(proc.stdout.count("already finished, skipping"), 2)
            self.assertEqual(self._groups_run(calls), NOTEBOOK_GROUPS[2:4])
            self.assertIn("Slice 'short_4m' finished. Review it with Step 5", proc.stdout)

            (results / "continue_after_short_4m").touch()
            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(self._groups_run(calls), NOTEBOOK_GROUPS[4:])
            self.assertNotIn("finished. Review it with Step 5", proc.stdout)

            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(self._groups_run(calls), [])
            self.assertEqual(proc.stdout.count("already finished, skipping"), 6)
            self.assertEqual(sorted(p.name for p in results.iterdir() if p.is_dir()), sorted(GROUP_DIRS))

    def test_step4_stops_at_a_failed_group_and_resumes_without_repeating_finished_ones(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            env = self._step4_sandbox(sandbox)
            results = sandbox / "content" / "p003b"
            proc, calls = self._run_bash_cell("# Step 4", sandbox, FAIL_GROUP=GROUP_DIRS[0], **env)
            self.assertEqual(proc.returncode, 3)
            self.assertEqual(self._groups_run(calls), NOTEBOOK_GROUPS[:1])
            self.assertFalse((results / GROUP_DIRS[0] / "summary.json").exists())
            self.assertIn(
                f"simulated failure for {GROUP_DIRS[0]}",
                (results / GROUP_DIRS[0] / "run.log").read_text(encoding="utf-8"),
            )
            # The failed attempt left only its log: the group is run again, not counted as finished
            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(self._groups_run(calls), NOTEBOOK_GROUPS[:2])

        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            env = self._step4_sandbox(sandbox)
            results = sandbox / "content" / "p003b"
            results.mkdir(parents=True)
            (results / "continue_after_smoke_45s").touch()
            (results / "continue_after_short_4m").touch()
            proc, calls = self._run_bash_cell("# Step 4", sandbox, FAIL_GROUP=GROUP_DIRS[3], **env)
            self.assertEqual(proc.returncode, 3)
            self.assertEqual(self._groups_run(calls), NOTEBOOK_GROUPS[:4])
            self.assertFalse((results / GROUP_DIRS[3] / "summary.json").exists())
            self.assertEqual(len(list(results.glob("*/summary.json"))), 3)

            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(self._groups_run(calls), NOTEBOOK_GROUPS[3:])
            self.assertEqual(proc.stdout.count("already finished, skipping"), 3)
            self.assertEqual(len(list(results.glob("*/summary.json"))), 6)

    def test_step4_gate_failure_runs_no_group(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            env = self._step4_sandbox(sandbox)
            proc, calls = self._run_bash_cell("# Step 4", sandbox, GATE_FAIL="1", **env)
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(len(calls), 1)  # the L4 check first: no verifier and no group after it
            self.assertFalse((sandbox / "content" / "p003b").exists())

    def test_step4_verifies_the_bundle_manifest_before_any_group(self):
        # Entered directly, without the slices Step 3 would have prepared
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            env = self._step4_sandbox(sandbox, with_data=False)
            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual([call[:2] for call in calls], [["python", "deploy/cuda/check_env.py"], ["python", "scripts/prepare_aishell4.py"]])
            self.assertNotIn("--allow-online", calls[1])  # nothing is downloaded to make up for it
            self.assertIn("MISMATCH: smoke_45s: audio file missing", proc.stdout)
            self.assertIn("MISMATCH: overlap_3m: gt file missing", proc.stdout)
            self.assertNotIn("already finished, skipping", proc.stdout)
            self.assertFalse((sandbox / "content" / "p003b").exists())

        # A WAV or a GT changed after the first slice: same stop, the finished groups stay as they were
        for changed in (("audio", "smoke_45s.wav"), ("gt", "overlap_3m_gt.json")):
            with self.subTest(changed="/".join(changed)), tempfile.TemporaryDirectory() as tmpdir:
                sandbox = Path(tmpdir)
                env = self._step4_sandbox(sandbox)
                results = sandbox / "content" / "p003b"
                proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(len(list(results.glob("*/summary.json"))), 2)
                path = sandbox / "work" / "data" / "public" / "aishell4" / changed[0] / changed[1]
                if path.suffix == ".wav":
                    path.write_bytes(path.read_bytes()[:-2] + b"\xff\xff")
                else:
                    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=4), encoding="utf-8")
                (results / "continue_after_smoke_45s").touch()

                proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(len(calls), 2)  # L4 check and verifier: no group skipped or run
                self.assertIn(f"MISMATCH: {path.stem.removesuffix('_gt')}: ", proc.stdout)
                self.assertNotIn("already finished, skipping", proc.stdout)
                self.assertEqual(len(list(results.glob("*/summary.json"))), 2)

    def test_step4_skips_only_complete_groups_and_stops_at_a_broken_one(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            env = self._step4_sandbox(sandbox)
            results = sandbox / "content" / "p003b"
            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            (results / "continue_after_smoke_45s").touch()
            broken = results / GROUP_DIRS[1]
            (broken / "summary.json").write_text("{", encoding="utf-8")  # a runtime that died while writing
            intact = {path: path.read_bytes() for path in (results / GROUP_DIRS[0]).iterdir()}

            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(self._groups_run(calls), [])  # later groups included
            self.assertEqual(proc.stdout.count("already finished, skipping"), 1)
            self.assertIn(f"{GROUP_DIRS[1]} was not run: its result is incomplete or inconsistent", proc.stderr)
            self.assertIn("summary.json cannot be read", proc.stderr)
            self.assertIn(f"To run this group again: move {broken} out of {results}, then re-run this cell.", proc.stderr)
            # The valid group and the broken one are both left as they are
            self.assertEqual({path: path.read_bytes() for path in (results / GROUP_DIRS[0]).iterdir()}, intact)
            self.assertEqual((broken / "summary.json").read_text(encoding="utf-8"), "{")

            # Following the instruction: with the broken directory moved away, the group runs and the slice goes on
            broken.rename(sandbox / "moved_away")
            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(self._groups_run(calls), NOTEBOOK_GROUPS[1:4])

    def test_step4_stops_at_a_prediction_that_does_not_match_its_summary(self):
        # Run 2's prediction replaced by one from another slice and run: valid file name and backend, wrong contents
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            env = self._step4_sandbox(sandbox)
            results = sandbox / "content" / "p003b"
            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            path = results / GROUP_DIRS[1] / "summary.run2.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps({**data, "audio": "short_4m.wav", "measured_run": 1}), encoding="utf-8")
            (results / "continue_after_smoke_45s").touch()

            proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(self._groups_run(calls), [])
            self.assertIn(f"{GROUP_DIRS[1]} was not run", proc.stderr)
            self.assertIn("summary.run2.json has audio='short_4m.wav', expected 'smoke_45s.wav'", proc.stderr)
            self.assertIn("summary.run2.json has measured_run=1, expected 2", proc.stderr)
            self.assertIn(f"move {results / GROUP_DIRS[1]} out of {results}, then re-run this cell.", proc.stderr)

    def test_step4_rejects_r1_01_config_mismatches_and_r1_02_broken_predictions(self):
        from src.eval.provenance import compute_config_sha256

        cases = {
            "batch_2_rehashed": (
                "summary.json",
                lambda d: {
                    **d,
                    "provenance": {
                        **d["provenance"],
                        "effective_config": {**d["provenance"]["effective_config"], "max_chunks_per_batch": 2},
                        "config_sha256": compute_config_sha256({**d["provenance"]["effective_config"], "max_chunks_per_batch": 2}),
                    },
                },
                "expected",
            ),
            "changed_config_only": (
                "summary.json",
                lambda d: {
                    **d,
                    "provenance": {
                        **d["provenance"],
                        "effective_config": {**d["provenance"]["effective_config"], "max_chunks_per_batch": 2},
                    },
                },
                "does not match recomputed effective_config SHA-256",
            ),
            "bad_sha": (
                "summary.json",
                lambda d: {**d, "provenance": {**d["provenance"], "config_sha256": "a" * 64}},
                "provenance.config_sha256=",
            ),
            "missing_effective_config": (
                "summary.json",
                lambda d: {**d, "provenance": {k: v for k, v in d["provenance"].items() if k != "effective_config"}},
                "missing provenance.effective_config object",
            ),
            "nonempty_text_empty_lists": (
                "summary.run1.json",
                lambda d: {**d, "turns": [], "segments": []},
                "has speech text but no scorable turns",
            ),
            "segments_null": (
                "summary.run1.json",
                lambda d: {**d, "segments": [None]},
                "segments[0] is not an object",
            ),
            "missing_turns": (
                "summary.run1.json",
                lambda d: {k: v for k, v in d.items() if k != "turns"},
                "missing list field 'turns'",
            ),
        }
        for label, (target_file, mutate, expected_msg) in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmpdir:
                sandbox = Path(tmpdir)
                env = self._step4_sandbox(sandbox)
                results = sandbox / "content" / "p003b"
                proc, _ = self._run_bash_cell("# Step 4", sandbox, **env)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                (results / "continue_after_smoke_45s").touch()

                broken_group = results / GROUP_DIRS[1]
                target = broken_group / target_file
                before_bytes = json.dumps(mutate(json.loads(target.read_text(encoding="utf-8"))))
                target.write_text(before_bytes, encoding="utf-8")
                intact = {path: path.read_bytes() for path in (results / GROUP_DIRS[0]).iterdir()}

                proc, calls = self._run_bash_cell("# Step 4", sandbox, **env)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(self._groups_run(calls), [])
                self.assertEqual(proc.stdout.count("already finished, skipping"), 1)
                self.assertIn(f"{GROUP_DIRS[1]} was not run: its result is incomplete or inconsistent", proc.stderr)
                self.assertIn(expected_msg, proc.stderr)
                self.assertEqual({path: path.read_bytes() for path in (results / GROUP_DIRS[0]).iterdir()}, intact)
                self.assertEqual(target.read_text(encoding="utf-8"), before_bytes)

    def test_step3_gates_then_downloads_then_verifies_against_the_published_manifest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            manifest = sandbox / "work" / "data" / "public" / "aishell4" / "manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('{"published": true}\n', encoding="utf-8")
            content = sandbox / "content"

            proc, calls = self._run_bash_cell("# Step 3", sandbox)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(
                calls,
                [
                    [
                        "python", "deploy/cuda/check_env.py", "--require-cuda", "--out",
                        f"{content}/env_check.json", "--require-gpu", "NVIDIA L4",
                    ],
                    ["python", "scripts/prepare_aishell4.py", "--allow-online", "--manifest", f"{content}/manifest_regenerated.json"],
                    [
                        "python", "scripts/prepare_aishell4.py", "--verify-only",
                        "--manifest", f"{content}/manifest_published.json",
                        "--slices", "smoke_45s", "short_4m", "overlap_3m",
                    ],
                ],
            )
            self.assertEqual((content / "manifest_published.json").read_text(encoding="utf-8"), '{"published": true}\n')

            proc, calls = self._run_bash_cell("# Step 3", sandbox, GATE_FAIL="1")
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(len(calls), 1)
            self.assertNotIn("--allow-online", [arg for call in calls for arg in call])  # gate first, no download

        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            manifest = sandbox / "work" / "data" / "public" / "aishell4" / "manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}\n", encoding="utf-8")
            proc, calls = self._run_bash_cell("# Step 3", sandbox, VERIFY_FAIL="1")
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(len(calls), 3)  # gate, download, verify: nothing follows a mismatch

    def test_step2_only_installs_and_then_requires_an_l4(self):
        body = _bash_body("# Step 2")
        syntax = subprocess.run(["bash", "-n"], input=body, capture_output=True, text=True, check=False)
        self.assertEqual(syntax.returncode, 0, msg=syntax.stderr)
        commands = [line for line in body.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        self.assertEqual(commands[0], "set -euo pipefail")
        installs = [line for line in commands if line.startswith("pip install")]
        self.assertEqual(len(installs), 2)
        self.assertIn('"transformers[torch,audio] @ git+https://github.com/huggingface/transformers"', installs[0])
        self.assertIn('"senko @ git+https://github.com/narcotic-sh/senko.git"', installs[1])
        self.assertEqual(len(commands), 5)
        self.assertEqual(commands[-2], "pip freeze > /content/pip_freeze.txt")  # what pip resolved, commit included
        self.assertEqual(
            commands[-1],
            'python deploy/cuda/check_env.py --require-cuda --out /content/env_check.json --require-gpu "NVIDIA L4"',
        )

    def test_cells_agree_on_working_directory_output_paths_and_slices(self):
        step1, step3, step4, step5 = (_notebook_cell(f"# Step {n}") for n in (1, 3, 4, 5))
        self.assertIn('TARGET_DIR = pathlib.Path("/content/ASR")', step1)
        self.assertIn("os.chdir(TARGET_DIR)", step1)
        self.assertIn('os.chdir("/content/ASR")', step5)
        self.assertIn("out=/content/p003b", step4)
        self.assertIn('results = root / "p003b"', step5)
        self.assertEqual(
            re.findall(r"run_group cohere-\S+ (\S+)", step4),
            ["smoke_45s", "smoke_45s", "short_4m", "short_4m", "overlap_3m", "overlap_3m"],
        )
        self.assertEqual(re.findall(r"run_group (cohere-\S+)", step4), [backend for backend, _ in NOTEBOOK_GROUPS])
        self.assertIn("--slices smoke_45s short_4m overlap_3m", step3.replace("\\\n  ", " "))
        self.assertIn("--slices smoke_45s short_4m overlap_3m", step4.replace("\\\n  ", " "))
        # One check for both cells: Step 4 asks for it through stdin, Step 5 imports it
        self.assertIn("from scripts.gpu_benchmark import expected_config_for_argv, group_status", step4)
        self.assertIn("from scripts.gpu_benchmark import expected_config_for_argv, group_spec, group_status", step5)
        self.assertIn('--gt "$data/gt/${slice}_gt.json"', step4)
        self.assertIn('_gt.json"', step5)
        for name in ("env_check.json", "pip_freeze.txt", "manifest_published.json", "manifest_regenerated.json"):
            self.assertIn(f'"{name}"', step5)  # everything the run recorded travels with the results


STEP1_RUNNER = '''import io, pathlib, sys, tarfile, types
prov_src = pathlib.Path(sys.argv[2]).read_bytes()
fake = types.ModuleType("google.colab")
fake.files = fake
def upload():
    data = b'{"git_commit": "' + b"c" * 40 + b'", "git_dirty": false}'
    with tarfile.open("uploaded.tar.gz", "w:gz") as tf:
        for name, content in (
            ("ASR/scripts/gpu_benchmark.py", data),
            ("ASR/.bundle_version.json", data),
            ("ASR/src/__init__.py", b""),
            ("ASR/src/eval/__init__.py", b""),
            ("ASR/src/eval/provenance.py", prov_src),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return {"uploaded.tar.gz": b""}
fake.upload = upload
pkg = types.ModuleType("google")
pkg.colab = fake
sys.modules["google"] = pkg
sys.modules["google.colab"] = fake
exec(compile(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"), "cell", "exec"))
'''


def _make_bundle(path: Path) -> str:
    """A real tarball holding the files Step 1 checks; returns its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = b'{"git_commit": "' + b"c" * 40 + b'", "git_dirty": false}'
    prov_src = (REPO_ROOT / "src" / "eval" / "provenance.py").read_bytes()
    with tarfile.open(path, "w:gz") as tf:
        for name, content in (
            ("ASR/scripts/gpu_benchmark.py", data),
            ("ASR/.bundle_version.json", data),
            ("ASR/src/__init__.py", b""),
            ("ASR/src/eval/__init__.py", b""),
            ("ASR/src/eval/provenance.py", prov_src),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestColabNotebookStep1Offline(unittest.TestCase):
    """Runs the Step 1 cell with a fake google.colab against a real minimal bundle."""

    def _run(self, sandbox: Path, *, env: dict[str, str]) -> subprocess.CompletedProcess:
        content = sandbox / "content"
        content.mkdir(parents=True, exist_ok=True)
        cell = sandbox / "step1.py"
        cell.write_text(_notebook_cell("# Step 1").replace("/content", str(content)), encoding="utf-8")
        runner = sandbox / "runner.py"
        runner.write_text(STEP1_RUNNER, encoding="utf-8")
        clean_env = {k: v for k, v in os.environ.items() if k not in {"ASR_REPO_URL", "ASR_BUNDLE_SHA256"}}
        return subprocess.run(
            [sys.executable, str(runner), str(cell), str(REPO_ROOT / "src" / "eval" / "provenance.py")],
            cwd=str(sandbox),
            env={**clean_env, **env},
            capture_output=True,
            text=True,
            check=False,
        )

    def test_step1_replaces_stale_tree_and_rejects_changed_content(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            bundle = sandbox / "content/asr_deploy_bundle.tar.gz"
            stale = bundle.parent / "ASR/scripts/old.py"
            stale.parent.mkdir(parents=True)
            stale.write_text("stale")
            export_deploy_bundle(bundle, repo_root=REPO_ROOT)
            proc = self._run(sandbox, env={})
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(stale.exists())
            root = bundle.parent / "ASR"
            (root / "README.md").write_text("changed")
            with tarfile.open(bundle, "w:gz") as archive:
                archive.add(root, arcname="ASR")
            proc = self._run(sandbox, env={})
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Bundle content fingerprint mismatch", proc.stderr)

    def test_step1_prints_the_digest_and_the_bundle_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            bundle = sandbox / "content" / "asr_deploy_bundle.tar.gz"
            digest = _make_bundle(bundle)
            proc = self._run(sandbox, env={})
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn(f"Bundle SHA-256: {digest}", proc.stdout)
            self.assertIn('Code snapshot: {"git_commit": "' + "c" * 40, proc.stdout)
            self.assertIn(f"Working directory ready: {(sandbox / 'content' / 'ASR').resolve()}", proc.stdout)
            self.assertTrue((sandbox / "content" / "ASR" / "scripts" / "gpu_benchmark.py").is_file())
            self.assertTrue(bundle.is_file())  # the snapshot stays for the record

    def test_step1_accepts_the_accepted_digest_in_any_case_and_stops_on_another(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            digest = _make_bundle(sandbox / "content" / "asr_deploy_bundle.tar.gz")
            proc = self._run(sandbox, env={"ASR_BUNDLE_SHA256": digest.upper()})
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((sandbox / "content" / "ASR").is_dir())

            shutil.rmtree(sandbox / "content" / "ASR")
            proc = self._run(sandbox, env={"ASR_BUNDLE_SHA256": "f" * 64})
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(f"differs from ASR_BUNDLE_SHA256={'f' * 64}", proc.stderr)
            self.assertFalse((sandbox / "content" / "ASR").exists())  # another bundle is never unpacked

    def test_step1_asks_for_the_upload_when_no_bundle_is_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = Path(tmpdir)
            proc = self._run(sandbox, env={})
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Upload asr_deploy_bundle.tar.gz", proc.stdout)
            self.assertFalse((sandbox / "uploaded.tar.gz").exists())  # renamed to the bundle path, as the cell says
            bundle = sandbox / "content" / "asr_deploy_bundle.tar.gz"
            self.assertIn(f"Bundle SHA-256: {hashlib.sha256(bundle.read_bytes()).hexdigest()}", proc.stdout)
            self.assertIn('Code snapshot: {"git_commit": "' + "c" * 40, proc.stdout)


if __name__ == "__main__":
    unittest.main()
