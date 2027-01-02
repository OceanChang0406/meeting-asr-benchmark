import hashlib
import json
import os
import sys
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts import score
from src.asr.native_mlx import MOSS, QWEN, generate, prediction, run_native


def moss(text, tokens=10):
    return prediction(MOSS, dict(text=text, generation_tokens=tokens, max_tokens=20), 5)


def chunk(**changes):
    return dict(start=0, end=5, text="甲", finish_reason="eos", truncated=False) | changes


def qwen(chunks, text="甲"):
    return prediction(QWEN, dict(text=text, truncated=False, finish_reason="eos", chunks=chunks), 5)


class NativeTests(unittest.TestCase):
    def test_overlapping_ties(self):
        result = moss("[0][S02]乙[5.01][0][S01]甲[1]")
        self.assertEqual(result["clipped_ends"], 1)
        self.assertEqual(result["speaker_count"], 2)
        self.assertEqual([t["text"] for t in result["turns"]], ["甲", "乙"])
        self.assertEqual(result["turns"][1]["end"], 5)

    def test_invalid_moss(self):
        for text in ("", "[0][S01]甲[1]extra", "[1][S01]a[1]", "[0][S01]a[6]",
                     "[0][S01]a[1][S02]b[3]", "[0][S01] [1]"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                moss(text)

    def test_limit(self):
        with self.assertRaises(ValueError):
            moss("[0][S01]甲[1]", 20)

    def test_repetition_is_preserved(self):
        result = moss("[0][S01]" + "哈" * 18 + "[1]")
        self.assertTrue(result["repetition_warning"])
        self.assertEqual(result["turns"][0]["text"], "哈" * 18)

    def test_incomplete_qwen(self):
        raw = dict(text="甲", truncated=False, finish_reason="eos", chunks=[chunk()])
        for change in [dict(text=" "), dict(truncated=True), dict(finish_reason="length"),
                       dict(chunks=[chunk(finish_reason="length")]), dict(chunks=[chunk(truncated=True)])]:
            with self.assertRaises(ValueError):
                prediction(QWEN, raw | change, 5)

    def test_text_only_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt, pred, report = (Path(tmp) / name for name in ["gt", "pred", "report"])
            gt.write_text(json.dumps(moss("[0][S01]甲[1]")))
            pred.write_text(json.dumps(dict(qwen([chunk()]), rtf=0.123456)))
            args = ["score", str(gt), str(pred), "--out", str(report)]
            with patch.object(sys, "argv", args):
                score.main()
            row = json.loads(report.read_text())["results"][0]
            self.assertEqual(row["cer"]["cer"], 0)
            self.assertEqual(row["rtf"], 0.1235)
            for key in ("cpcer", "der_collar", "der_strict", "hyp_speakers"):
                self.assertIsNone(row[key])
            with patch.object(sys, "argv", args + ["--window-end", "1"]), self.assertRaises(SystemExit):
                score.main()

    def test_yaml_cannot_launch_an_interpreter(self):
        from scripts.benchmark import build_parser

        with self.assertRaisesRegex(ValueError, "command line"):
            build_parser(pre_defaults={"mlx_python": "untrusted"})

    def test_qwen_timeline(self):
        for chunks in ([], [chunk(start=-1)], [chunk(start=3, end=1)], [chunk(end=9)],
                       [chunk(end=1)], [chunk(start=1)], [chunk(end=float("nan"))],
                       [chunk(end=float("inf"))], [chunk(start=True)], [chunk(end=0)],
                       [chunk(end=1), chunk(start=2, text="")], [chunk(end=3), chunk(start=2, text="")]):
            with self.subTest(chunks=chunks), self.assertRaises(ValueError):
                qwen(chunks)

    def test_qwen_text_conservation(self):
        with self.assertRaises(ValueError):
            qwen([chunk(text="乙")])
        with self.assertRaises(ValueError):
            qwen([chunk(text="。")], "。")
        text = "甲，乙。"
        self.assertEqual(qwen([chunk(end=2), chunk(start=2.000000001, text="乙")], text)["text"], text)

    def test_moss_residual_control_tokens(self):
        for words in ("甲[-1]", "甲[1.0", "甲]", "甲[S03]", "甲[+0.2]", "甲[S1.2]"):
            with self.subTest(words=words), self.assertRaises(ValueError):
                moss(f"[0][S01]{words}[2]")

    def test_moss_requires_speech(self):
        for words in ("[noise]", "。。", "[Silence]…"):
            with self.subTest(words=words), self.assertRaises(ValueError):
                moss(f"[0][S01]{words}[2]")
        self.assertEqual(moss("[0][S01]甲[noise]乙[2]")["turns"][0]["text"], "甲[noise]乙")

    def test_moss_clip_boundary(self):
        raw = dict(text="[0][S01]甲[45.06]", generation_tokens=10, max_tokens=20)
        result = prediction(MOSS, raw, 45.01)
        self.assertEqual(result["turns"][0]["end"], 45.01)
        self.assertEqual(result["clipped_ends"], 1)
        with self.assertRaises(ValueError):
            prediction(MOSS, raw, 45.009)

    def test_speech_repetition(self):
        clean = moss("[0][S01]甲" + "[noise]" * 8 + "[1]")
        self.assertFalse(clean["repetition_warning"])
        repeated = moss("[0][S01]" + "我們今天來看一下，" * 6 + "[1]")
        self.assertEqual(repeated["max_phrase_repeat"], 6)
        self.assertTrue(repeated["repetition_warning"])

    def test_invalid_types(self):
        raw = dict(text="[0][S01]甲[1]", generation_tokens=1, max_tokens=20)
        for value in (float("nan"), True, None):
            with self.assertRaises(ValueError):
                prediction(MOSS, raw, value)
            for key in ("generation_tokens", "max_tokens"):
                with self.assertRaises(ValueError):
                    prediction(MOSS, raw | {key: value}, 5)
            with self.assertRaises(ValueError):
                qwen([chunk(truncated=value)])
            with self.assertRaises(ValueError):
                prediction(QWEN, dict(text="甲", chunks=[chunk()], truncated=value, finish_reason="eos"), 5)

    def test_text_only_isolation(self):
        from src.eval.baseline_audit import inventory_predictions
        from src.eval.metrics import load_diarization_turns_from_benchmark_json, load_turns_from_benchmark_json

        data = qwen([chunk()])
        for load in (load_turns_from_benchmark_json, load_diarization_turns_from_benchmark_json):
            with self.assertRaisesRegex(ValueError, "text_only"):
                load(data)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.json"
            path.write_text(json.dumps(data))
            isolated = inventory_predictions([path], {})["isolated"]
            self.assertIn("text_only_prediction", isolated[0]["issues"])

    def test_isolated_worker(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.asr.native_mlx.subprocess.run") as run:
            model = Path(tmp)
            python = model / "python"
            python.symlink_to(sys.executable)
            run.return_value.stdout = json.dumps({"raw_output": chunk(chunks=[chunk()])})
            result = run_native(QWEN, model / "a.wav", 5, model, python)
            self.assertTrue(result["text_only"])
            self.assertEqual(run.call_args.args[0][:3], [str(python.absolute()), "-I", "-B"])
            self.assertTrue(run.call_args.kwargs["check"])

    def test_native_worker_failure_modes(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.asr.native_mlx.subprocess.run") as run:
            root = Path(tmp)
            for failure, message in [(subprocess.TimeoutExpired("worker", 600), "timed out"),
                                     (subprocess.CalledProcessError(3, "worker"), "status 3")]:
                run.side_effect = failure
                with self.assertRaisesRegex(RuntimeError, message):
                    run_native(MOSS, root / "a.wav", 30, root, Path(sys.executable))
                self.assertEqual(run.call_args.kwargs["timeout"], 600)
            run.side_effect = None
            for data in (b"malformed", b"[]", b"{}", b'{"raw_output": null}'):
                run.return_value.stdout = data
                with self.assertRaises(ValueError):
                    run_native(QWEN, root / "a.wav", 3600, root, Path(sys.executable))
                self.assertEqual(run.call_args.kwargs["timeout"], 10800)

    def test_presets_and_cache_overrides(self):
        from scripts import benchmark
        for backend, preset, mode in [(MOSS, "m4", "verbatim"), (QWEN, "m4", "verbatim"),
                                      ("cohere-2b-senko", "m4", "clean"),
                                      ("cohere-2b-cuda-senko", "cuda", "clean")]:
            argv = [backend, "a.wav", "out.json", "--config", str(benchmark.REPO_ROOT / f"configs/{preset}_default.yaml")]
            args, _ = benchmark.parse_args(argv)
            self.assertEqual(args.transcript_mode, mode)
            self.assertFalse(args.allow_online)
            self.assertTrue(benchmark.parse_args(argv + ["--allow-online"])[0].allow_online)
        with patch.dict(os.environ):
            for online in (False, True):
                benchmark.configure_cache_mode(online)
                for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
                    self.assertEqual(os.environ.get(name), None if online else "1")

    def test_generation_contract(self):
        mx, session = MagicMock(), MagicMock()
        modules = {"mlx": MagicMock(core=mx), "mlx.core": mx, "mlx_qwen3_asr": MagicMock(Session=session)}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), patch(
            "src.asr.native_mlx.version", return_value="test"
        ):
            model = Path(tmp)
            config = model / "config.json"
            config.write_text('{"model_type":"moss_transcribe_diarize"}')
            weights = model / "model.safetensors"
            weights.write_bytes(b"test")
            mx.default_device.return_value = mx.cpu
            with self.assertRaises(RuntimeError):
                generate(MOSS, model, "a.wav")
            mx.default_device.return_value = mx.gpu
            with self.assertRaisesRegex(ValueError, "8-bit"):
                generate(MOSS, model, "a.wav")
            engine = session.return_value
            engine.config.text_config.hidden_size = 2048
            engine.config.audio_config.encoder_layers = 24
            engine.transcribe.return_value = SimpleNamespace(**chunk(chunks=[chunk()]))
            result = generate(QWEN, model, "a.wav")
            session.assert_called_once_with(str(model), dtype=mx.float16)
            self.assertNotIn("dtype", engine.transcribe.call_args.kwargs)
            self.assertEqual(result["settings"]["dtype"], "float16")
            digest = hashlib.sha256()
            for path in (config, weights):
                digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
            self.assertEqual(result["models"][QWEN], digest.hexdigest())

    def test_native_cli(self):
        from scripts import benchmark

        with tempfile.TemporaryDirectory() as tmp, patch.object(benchmark, "run_native") as run, patch.object(
            benchmark, "collect_provenance", return_value={}
        ) as provenance, patch.dict(os.environ), patch.object(benchmark, "load_dotenv"):
            audio, output = Path(tmp) / "a.wav", Path(tmp) / "out.json"
            with wave.open(str(audio), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(32000))
            args = [QWEN, str(audio), str(output), "--model-dir", tmp, "--mlx-python", sys.executable]
            with self.assertRaises(SystemExit):
                benchmark.main(args + ["--transcript-mode", "clean"])
            run.assert_not_called()
            run.return_value = dict(processing_seconds=0.2, worker_rss_bytes=1234, settings={"dtype": "float16"})
            benchmark.main(args + ["--config", str(benchmark.REPO_ROOT / "configs/m4_default.yaml")])
            self.assertEqual(json.loads(output.read_text())["peak_process_rss_bytes"], 1234)
            self.assertEqual(provenance.call_args.kwargs["device"], "mlx-metal")
            self.assertEqual(provenance.call_args.kwargs["effective_config"],
                             dict(backend=QWEN, offset=0.0, dtype="float16"))
