import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.benchmark import load_yaml_defaults, parse_args
from src.alignment.aligner import align_words_to_turns
from src.asr.cohere_vllm import parse_openai_verbose_words, transformers_revision
from src.diarization.senko_runner import resolve_senko_device
from src.pipeline.fast import (
    get_peak_mlx_bytes,
    run_cohere_cuda_senko,
    run_cohere_vllm_senko,
    safe_package_version,
)
from src.pipeline.hybrid import run_hybrid_cohere_vibevoice


class TestRefactorIsolationAndConfig(unittest.TestCase):
    def test_yaml_lists_flags_and_nulls(self):
        import argparse
        from scripts.benchmark import validate_yaml_defaults

        from scripts.gpu_benchmark import build_gpu_benchmark_parser

        gpu = build_gpu_benchmark_parser({"concurrency": [1, 4]})
        self.assertEqual(gpu.get_default("concurrency"), [1, 4])
        parser = argparse.ArgumentParser()
        parser.add_argument("--levels", type=int, nargs="+", choices=[1, 4])
        parser.add_argument("--concurrency", type=int, nargs="*", default=[])
        parser.add_argument("--enable", action="store_true")
        parser.add_argument("--disable", action="store_false")
        parser.add_argument("--price", type=float)
        valid = dict(levels=[1, 4], concurrency=[], enable=True, disable=False, price=None)
        self.assertEqual(validate_yaml_defaults(parser, valid), valid)
        for invalid in (dict(levels=[]), dict(levels=[4, 2]), dict(levels=[True]),
                        dict(concurrency=[1, None]), dict(concurrency=4), dict(enable="false"),
                        dict(disable=1), dict(enable=None), dict(concurrency=None)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_yaml_defaults(parser, invalid)

    def test_importing_pipeline_and_cli_does_not_import_mlx(self):
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys; "
            "import src.pipeline.fast, src.pipeline.hybrid, src.asr.cohere_vllm, "
            "src.diarization.senko_runner, scripts.benchmark, scripts.gpu_benchmark, deploy.cuda.check_env; "
            "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": str(repo_root)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_get_peak_mlx_bytes_zero_when_unloaded(self):
        with patch.dict(sys.modules, {"mlx.core": None}):
            self.assertEqual(get_peak_mlx_bytes(), 0)

    def test_safe_package_version_missing_returns_none(self):
        self.assertIsNone(safe_package_version("nonexistent-package-xyz-123"))

    def test_yaml_config_and_cli_override_precedence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Path(tmpdir) / "cfg.yaml"
            cfg.write_text(
                "transcript_mode: clean\nsenko-mer-cos: 0.81\nsenko_device: cuda\n",
                encoding="utf-8",
            )
            defaults = load_yaml_defaults(cfg)
            self.assertEqual(defaults["senko_mer_cos"], 0.81)

            args, _ = parse_args(
                [
                    "cohere-2b-senko",
                    "in.wav",
                    "out.json",
                    "--config",
                    str(cfg),
                    "--senko-mer-cos",
                    "0.83",
                ]
            )
            self.assertEqual(args.transcript_mode, "clean")
            self.assertEqual(args.senko_device, "cuda")
            self.assertEqual(args.senko_mer_cos, 0.83)

    def test_resolve_senko_device_explicit_and_platform(self):
        self.assertEqual(resolve_senko_device("cuda"), "cuda")
        with patch.object(sys, "platform", "linux"):
            with patch.dict(sys.modules, {"torch": type("T", (), {"cuda": type("C", (), {"is_available": staticmethod(lambda: True)})()})()}):
                self.assertEqual(resolve_senko_device("auto"), "cuda")

    def test_parse_openai_verbose_words_and_align(self):
        payload = {
            "text": "你好世界。",
            "words": [
                {"word": "你好", "start": 0.12, "end": 0.48},
                {"word": "世界", "start": 0.52, "end": 0.96},
            ],
        }
        words = parse_openai_verbose_words(payload)
        self.assertEqual(len(words), 2)
        aligned = align_words_to_turns(
            words,
            [{"start": 0.0, "end": 1.2, "speaker": "SPEAKER_00"}],
        )
        self.assertEqual(len(aligned["turns"]), 1)
        self.assertEqual(aligned["turns"][0]["speaker"], "SPEAKER_00")
        self.assertEqual(aligned["turns"][0]["text"], "你好世界")

    def test_transformers_revision_and_cuda_vllm_model_revisions(self):
        self.assertEqual(
            transformers_revision(SimpleNamespace(config=SimpleNamespace(_commit_hash="b" * 40))),
            "b" * 40,
        )
        self.assertIsNone(
            transformers_revision(SimpleNamespace(config=SimpleNamespace(_commit_hash="  ")))
        )
        self.assertIsNone(transformers_revision(object()))

        fake_words = [{"text": "你", "start": 0.1, "end": 0.2}, {"text": "好", "start": 0.2, "end": 0.3}]
        fake_asr_out = {
            "text": "你好",
            "words": fake_words,
            "asr_seconds": 0.1,
            "alignment_fallbacks": [],
            "asr_non_punct_chars": 2,
        }
        fake_diar_out = {
            "diarization_seconds": 0.05,
            "senko_version": "0.2.2",
            "device_requested": "cuda",
            "device_used": "cuda",
            "segments_mode": "merged",
            "mer_cos": 0.81,
            "raw_speakers_detected": 1,
            "merged_speakers_detected": 1,
            "centroid_cosine_similarity": {},
            "timing_stats": {},
            "global_centroids": {},
            "selected_turns": [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"}],
            "merged_turns": [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"}],
            "raw_turns": [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"}],
        }

        with (
            patch("src.pipeline.fast.load_senko_diarizer", return_value=("DIAR", "cuda", 0.2)),
            patch("src.pipeline.fast.run_senko_diarization", return_value=fake_diar_out),
            patch(
                "src.pipeline.fast.load_cohere_transformers_cuda",
                return_value=("PROC", SimpleNamespace(config=SimpleNamespace(_commit_hash="b" * 40)), 0.5),
            ),
            patch("src.pipeline.fast.transcribe_cohere_transformers_cuda", return_value=fake_asr_out),
        ):
            out_cuda = run_cohere_cuda_senko(Path("dummy.wav"))
        self.assertEqual(out_cuda["models"]["CohereLabs/cohere-transcribe-2.0"], "b" * 40)

        with (
            patch("src.pipeline.fast.load_senko_diarizer", return_value=("DIAR", "cuda", 0.2)),
            patch("src.pipeline.fast.run_senko_diarization", return_value=fake_diar_out),
            patch(
                "src.pipeline.fast.load_cohere_transformers_cuda",
                return_value=("PROC", SimpleNamespace(), 0.5),
            ),
            patch("src.pipeline.fast.transcribe_cohere_transformers_cuda", return_value=fake_asr_out),
        ):
            out_cuda_missing = run_cohere_cuda_senko(Path("dummy.wav"))
        self.assertIsNone(out_cuda_missing["models"]["CohereLabs/cohere-transcribe-2.0"])

        with (
            patch("src.pipeline.fast.load_senko_diarizer", return_value=("DIAR", "cuda", 0.2)),
            patch("src.pipeline.fast.run_senko_diarization", return_value=fake_diar_out),
            patch("src.pipeline.fast.transcribe_cohere_vllm_http", return_value=fake_asr_out),
        ):
            out_vllm = run_cohere_vllm_senko(Path("dummy.wav"))
        self.assertIsNone(out_vllm["models"]["CohereLabs/cohere-transcribe-2.0-vllm"])

    def test_yaml_no_allow_online_override_and_invalid_key_rejection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_online = Path(tmpdir) / "cuda.yaml"
            cfg_online.write_text("allow_online: true\nsenko_device: cuda\n", encoding="utf-8")
            args, _ = parse_args(
                ["cohere-2b-cuda-senko", "in.wav", "out.json", "--config", str(cfg_online)]
            )
            self.assertTrue(args.allow_online)

            args_off, _ = parse_args(
                [
                    "cohere-2b-cuda-senko",
                    "in.wav",
                    "out.json",
                    "--config",
                    str(cfg_online),
                    "--no-allow-online",
                ]
            )
            self.assertFalse(args_off.allow_online)

            cfg_bad_key = Path(tmpdir) / "bad_key.yaml"
            cfg_bad_key.write_text("senko_mercos: 0.80\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_args(["cohere-2b-senko", "in.wav", "out.json", "--config", str(cfg_bad_key)])

            cfg_bad_choice = Path(tmpdir) / "bad_choice.yaml"
            cfg_bad_choice.write_text("senko_device: tpu\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_args(["cohere-2b-senko", "in.wav", "out.json", "--config", str(cfg_bad_choice)])

    def test_cohere_nano_cuda_senko_forwards_local_files_only(self):
        fake_asr_out = {
            "text": "測試",
            "words": [{"text": "測", "start": 0.1, "end": 0.2}, {"text": "試", "start": 0.2, "end": 0.3}],
            "asr_seconds": 0.1,
            "alignment_fallbacks": [],
            "asr_non_punct_chars": 2,
        }
        fake_diar_out = {
            "diarization_seconds": 0.05,
            "senko_version": "0.2.2",
            "device_requested": "cuda",
            "device_used": "cuda",
            "segments_mode": "merged",
            "mer_cos": 0.81,
            "raw_speakers_detected": 1,
            "merged_speakers_detected": 1,
            "centroid_cosine_similarity": {},
            "timing_stats": {},
            "global_centroids": {},
            "selected_turns": [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"}],
            "merged_turns": [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"}],
            "raw_turns": [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"}],
        }
        with (
            patch("src.pipeline.fast.load_senko_diarizer", return_value=("DIAR", "cuda", 0.2)),
            patch("src.pipeline.fast.run_senko_diarization", return_value=fake_diar_out),
            patch(
                "src.pipeline.fast.load_cohere_transformers_cuda",
                return_value=("PROC", SimpleNamespace(config=SimpleNamespace(_commit_hash="c" * 40)), 0.5),
            ) as mock_loader,
            patch("src.pipeline.fast.transcribe_cohere_transformers_cuda", return_value=fake_asr_out),
        ):
            out = run_cohere_cuda_senko(
                Path("dummy.wav"),
                backend="cohere-nano-cuda-senko",
                local_files_only=True,
            )
        mock_loader.assert_called_once_with(
            "CohereLabs/cohere-transcribe-2.0-nano",
            local_files_only=True,
        )
        self.assertEqual(out["models"]["CohereLabs/cohere-transcribe-2.0-nano"], "c" * 40)

    def test_run_hybrid_skips_vibevoice_load_when_no_overlap(self):
        fake_fast = {
            "models": {"mlx-community/cohere-transcribe-2.0-6bit": "rev", "senko": "0.2.2"},
            "transcript_mode": "clean",
            "senko_device_used": "cpu",
            "asr_setup_seconds": 0.2,
            "diarizer_setup_seconds": 0.1,
            "setup_seconds": 0.3,
            "asr_seconds": 0.4,
            "diarization_seconds": 0.1,
            "alignment_seconds": 0.01,
            "processing_seconds": 0.51,
            "peak_mlx_bytes": 100,
            "asr_non_punct_chars": 2,
            "aligned_non_punct_chars": 2,
            "fast_path_char_retention_ratio": 1.0,
            "char_retention_ratio": 1.0,
            "alignment_fallback_count": 0,
            "alignment_fallback_chunks": [],
            "speaker_count": 1,
            "speakers": ["SPEAKER_00"],
            "text": "你好",
            "words": [{"text": "你", "start": 0.1, "end": 0.3}, {"text": "好", "start": 0.3, "end": 0.5}],
            "unassigned_words": [],
            "segments": [
                {"text": "你", "start": 0.1, "end": 0.3, "speaker": "SPEAKER_00"},
                {"text": "好", "start": 0.3, "end": 0.5, "speaker": "SPEAKER_00"},
            ],
            "turns": [{"start": 0.1, "end": 0.5, "speaker": "SPEAKER_00", "text": "你好"}],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "mono.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 16000)
            with (
                patch(
                    "src.pipeline.hybrid.run_cohere_senko_core",
                    return_value=(dict(fake_fast), "DIAR", [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}], {}),
                ),
                patch(
                    "src.pipeline.hybrid.detect_overlaps_pyannote_seg",
                    return_value={
                        "device_used": "cpu",
                        "setup_seconds": 0.05,
                        "detection_seconds": 0.05,
                        "overlap_intervals": [],
                        "total_overlap_seconds": 0.0,
                    },
                ),
                patch("src.pipeline.hybrid.load_vibevoice_mlx_model") as mock_load_vv,
            ):
                res = run_hybrid_cohere_vibevoice(
                    wav_path,
                    audio_duration=1.0,
                    transcript_mode="clean",
                    senko_segments="merged",
                    senko_mer_cos=None,
                    senko_device="cpu",
                    pyannote_device="cpu",
                    overlap_min_sec=0.5,
                    fallback_pad_sec=3.0,
                    fallback_merge_gap=4.0,
                    min_window_overlap_sec=1.0,
                    max_window_seconds=60.0,
                    max_fallback_ratio=0.25,
                    local_files_only=True,
                )
        mock_load_vv.assert_not_called()
        self.assertEqual(res["vibevoice_setup_seconds"], 0.0)
        self.assertEqual(res["fallback_windows"], [])
        self.assertEqual(res["executed_fallback_windows_count"], 0)


if __name__ == "__main__":
    unittest.main()
