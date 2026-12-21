import contextlib
import importlib.metadata
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from src.diarization.senko_runner import resolve_senko_device
from deploy.cuda.check_env import (
    _vcs_commit,
    collect_env_report,
    evaluate_gpu_compatibility,
    main as check_env_main,
)
from scripts.gpu_benchmark import (
    BENCHMARK_GROUPS,
    GpuTelemetryMonitor,
    PersistentBenchmarkRunner,
    _read_cuda_peak_vram,
    compute_percentile,
    compute_throughput_and_cost,
    find_cuda_device_fallbacks,
    group_name,
    MEASURED_RUNS,
    group_spec,
    group_status,
    main as gpu_benchmark_main,
    resolve_requests_per_level,
    run_concurrency_sweep,
    summarize_latencies,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestGpuBenchmarkAndCudaEnv(unittest.TestCase):
    def test_vibevoice_raw_speech_requires_scorable_segments(self):
        from scripts.gpu_benchmark import _prediction_structure_problems

        pred = dict(backend="vibevoice", raw_output="你好世界", segments=[])
        self.assertTrue(_prediction_structure_problems("sample", pred))
        self.assertFalse(_prediction_structure_problems("sample", dict(pred, raw_output="")))

    def test_segments_only_vibevoice_and_null_transformers_word(self):
        from scripts.gpu_benchmark import _prediction_structure_problems
        from src.asr.cohere_vllm import extract_transformers_words

        segment = dict(start=0, end=1, text="甲", speaker=None)
        pred = dict(backend="vibevoice", segments=[segment])
        self.assertEqual(_prediction_structure_problems("sample", pred), [])
        self.assertTrue(_prediction_structure_problems("sample", dict(pred, segments=[None])))
        self.assertTrue(_prediction_structure_problems("sample", dict(pred, backend="cohere-2b-senko")))
        words = extract_transformers_words([dict(segment, text=None)], strict_timestamps=True)
        self.assertEqual(words, [{"text": "", "start": 0.0, "end": 1.0}])

    def test_telemetry_snapshot_excludes_late_sample(self):
        from scripts.gpu_benchmark import GpuTelemetryMonitor

        monitor = GpuTelemetryMonitor()

        class LateSample(dict):
            def __getitem__(self, key):
                if key == "gpu_utilization_pct":
                    monitor._samples.append(dict(gpu_utilization_pct=80, memory_used_bytes=999))
                return super().__getitem__(key)

        monitor._samples.append(LateSample(gpu_utilization_pct=10, memory_used_bytes=20))
        result = monitor.stop()
        self.assertEqual((result["sample_count"], result["vram_used_max_bytes"]), (1, 20))

    def test_percentiles_and_latency_summary(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(compute_percentile(vals, 50.0), 3.0, places=3)
        self.assertAlmostEqual(compute_percentile(vals, 95.0), 4.8, places=3)
        summary = summarize_latencies(vals)
        self.assertEqual(summary["min"], 1.0)
        self.assertEqual(summary["max"], 5.0)
        self.assertEqual(summary["mean"], 3.0)

    def test_throughput_and_cost_per_audio_hour(self):
        # 1800s audio processed in 36s -> 50 audio hours / wall hour; at NT$12/hr -> NT$0.24/audio-hr
        res = compute_throughput_and_cost(
            total_audio_seconds=1800.0,
            wall_clock_seconds=36.0,
            gpu_hourly_cost=12.0,
        )
        self.assertEqual(res["audio_hours_per_wall_hour"], 50.0)
        self.assertEqual(res["cost_per_audio_hour"], 0.24)

    def test_evaluate_gpu_compatibility_sm120_warnings(self):
        warns = evaluate_gpu_compatibility(
            sm_major=12,
            sm_minor=0,
            torch_version="2.5.1+cu124",
            cuda_version="12.4",
        )
        self.assertEqual(len(warns), 2)
        ok_warns = evaluate_gpu_compatibility(
            sm_major=12,
            sm_minor=0,
            torch_version="2.7.0+cu128",
            cuda_version="12.8",
        )
        self.assertEqual(ok_warns, [])

    def test_colab_notebook_valid_nbformat4_json(self):
        nb_path = REPO_ROOT / "deploy/cuda/colab_l4_benchmark.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 4)

    def test_persistent_runner_loads_once_across_warmup_and_measure(self):
        load_calls = {"asr": 0, "senko": 0}
        infer_calls = {"asr": 0, "senko": 0}

        def fake_load_asr(*args, **kwargs):
            load_calls["asr"] += 1
            return "PROC", SimpleNamespace(config=SimpleNamespace(_commit_hash="a" * 40)), 1.25

        def fake_load_senko(*args, **kwargs):
            load_calls["senko"] += 1
            return "DIAR", "cuda", 0.35

        def fake_transcribe(proc, model, audio, **kwargs):
            infer_calls["asr"] += 1
            return {
                "text": "你好",
                "words": [{"text": "你", "start": 0.1, "end": 0.2}, {"text": "好", "start": 0.2, "end": 0.3}],
                "asr_seconds": 0.2,
                "alignment_fallbacks": [],
                "asr_non_punct_chars": 2,
            }

        def fake_senko(diar, audio, **kwargs):
            infer_calls["senko"] += 1
            return {
                "diarization_seconds": 0.05,
                "selected_turns": [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"}],
                "senko_version": "0.2.2",
            }

        runner = PersistentBenchmarkRunner(backend="cohere-2b-cuda-senko", senko_device="cuda")
        with (
            patch("scripts.gpu_benchmark.load_cohere_transformers_cuda", side_effect=fake_load_asr),
            patch("scripts.gpu_benchmark.load_senko_diarizer", side_effect=fake_load_senko),
            patch("scripts.gpu_benchmark.transcribe_cohere_transformers_cuda", side_effect=fake_transcribe),
            patch("scripts.gpu_benchmark.run_senko_diarization", side_effect=fake_senko),
        ):
            cold = runner.load()
            self.assertAlmostEqual(cold, 1.6, places=4)
            # Simulate 2 warmup + 3 measure runs = 5 inferences
            for _ in range(5):
                out = runner.run_once(Path("dummy.wav"), 1.0)
                self.assertIn("a" * 40, out["models"].values())
                self.assertEqual(out["speaker_count"], 1)
            runner.close()

        self.assertEqual(load_calls["asr"], 1)
        self.assertEqual(load_calls["senko"], 1)
        self.assertEqual(infer_calls["asr"], 5)
        self.assertEqual(infer_calls["senko"], 5)

    def test_gpu_telemetry_monitor_aggregates_samples(self):
        import threading

        scripted = [
            {"gpu_utilization_pct": 40.0, "memory_used_bytes": 4_000_000_000},
            {"gpu_utilization_pct": 80.0, "memory_used_bytes": 8_000_000_000},
            {"gpu_utilization_pct": 60.0, "memory_used_bytes": 6_000_000_000},
        ]
        idx = 0
        all_sampled = threading.Event()

        def query():
            nonlocal idx
            if idx < len(scripted):
                val = scripted[idx]
                idx += 1
                if idx == len(scripted):
                    all_sampled.set()
                return val
            return None

        mon = GpuTelemetryMonitor(poll_interval=0.005, query_fn=query)
        mon.start()
        self.assertTrue(all_sampled.wait(timeout=1.0))
        tel = mon.stop()
        self.assertEqual(tel["sample_count"], 3)
        self.assertEqual(tel["gpu_util_max_pct"], 80.0)
        self.assertEqual(tel["vram_used_max_bytes"], 8_000_000_000)

        empty_mon = GpuTelemetryMonitor(poll_interval=0.01, query_fn=lambda: None)
        empty_mon.start()
        empty_tel = empty_mon.stop()
        self.assertEqual(empty_tel["sample_count"], 0)
        self.assertIsNone(empty_tel["gpu_util_max_pct"])
        self.assertIsNone(empty_tel["vram_used_max_bytes"])

    def test_concurrency_sweep_asr_only_and_end_to_end(self):
        self.assertEqual(resolve_requests_per_level(16, 0), 64)
        self.assertEqual(resolve_requests_per_level(4, 12), 12)

        def fake_vllm(audio, **kwargs):
            return {
                "text": "測試",
                "words": [{"text": "測", "start": 0.1, "end": 0.2}, {"text": "試", "start": 0.2, "end": 0.3}],
                "asr_seconds": 0.01,
                "asr_non_punct_chars": 2,
            }

        def fake_senko(diar, audio, **kwargs):
            return {
                "diarization_seconds": 0.01,
                "selected_turns": [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"}],
                "senko_version": "0.2.2",
            }

        with (
            patch("scripts.gpu_benchmark.transcribe_cohere_vllm_http", side_effect=fake_vllm),
            patch("scripts.gpu_benchmark.run_senko_diarization", side_effect=fake_senko),
        ):
            res = run_concurrency_sweep(
                Path("dummy.wav"),
                audio_duration=10.0,
                concurrency_levels=[4],
                modes=["asr-only", "end-to-end"],
                requests_per_level=12,
                diarizer="DIAR",
                gpu_hourly_cost=12.0,
                poll_interval=0.05,
                gpu_query_fn=lambda: {"gpu_utilization_pct": 75.0, "memory_used_bytes": 9_000_000_000},
            )
        for mode in ("asr-only", "end-to-end"):
            row = res[mode][0]
            self.assertEqual(row["total_requests"], 12)
            self.assertEqual(row["succeeded"], 12)
            self.assertEqual(row["failed"], 0)
            self.assertEqual(row["concurrency_mode"], mode)
            for stage in (
                "queue_wait_seconds",
                "asr_seconds",
                "diarization_queue_seconds",
                "diarization_seconds",
                "alignment_seconds",
                "service_seconds",
                "total_seconds",
            ):
                for stat_key in ("mean", "p50", "p95", "p99"):
                    self.assertIn(stat_key, row[stage])
            self.assertGreater(row["audio_hours_per_wall_hour"], 0.0)
            self.assertEqual(row["gpu_telemetry"]["gpu_util_max_pct"], 75.0)

        self.assertEqual(res["asr-only"][0]["diarization_workers"], 0)
        self.assertFalse(res["asr-only"][0]["diarization_serialized"])
        self.assertEqual(res["end-to-end"][0]["diarization_workers"], 1)
        self.assertTrue(res["end-to-end"][0]["diarization_serialized"])

    def test_end_to_end_concurrency_measures_diarization_lock_contention(self):
        import time

        def fast_vllm(audio, **kwargs):
            time.sleep(0.004)
            return {
                "text": "測試",
                "words": [{"text": "測", "start": 0.1, "end": 0.2}, {"text": "試", "start": 0.2, "end": 0.3}],
                "asr_seconds": 0.004,
                "asr_non_punct_chars": 2,
            }

        def slow_senko(diar, audio, **kwargs):
            time.sleep(0.025)
            return {
                "diarization_seconds": 0.025,
                "selected_turns": [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"}],
                "senko_version": "0.2.2",
            }

        with (
            patch("scripts.gpu_benchmark.transcribe_cohere_vllm_http", side_effect=fast_vllm),
            patch("scripts.gpu_benchmark.run_senko_diarization", side_effect=slow_senko),
        ):
            res = run_concurrency_sweep(
                Path("dummy.wav"),
                audio_duration=10.0,
                concurrency_levels=[4],
                modes=["asr-only", "end-to-end"],
                requests_per_level=8,
                diarizer="DIAR",
                poll_interval=0.02,
                gpu_query_fn=lambda: {"gpu_utilization_pct": 80.0, "memory_used_bytes": 10_000_000_000},
            )

        e2e_row = res["end-to-end"][0]
        self.assertEqual(e2e_row["mode_label"], "End-to-End concurrency (Single Diarization Worker)")
        self.assertEqual(e2e_row["diarization_workers"], 1)
        self.assertTrue(e2e_row["diarization_serialized"])
        # Because 4 workers finish fast ASR nearly simultaneously and share 1 diar_lock (25ms/req),
        # worst-case lock wait must clearly exceed a single diarization duration.
        self.assertGreater(e2e_row["diarization_queue_seconds"]["max"], 0.02)
        self.assertGreaterEqual(e2e_row["diarization_seconds"]["mean"], 0.02)
        self.assertGreaterEqual(e2e_row["total_seconds"]["mean"], e2e_row["service_seconds"]["mean"])

        asr_row = res["asr-only"][0]
        self.assertEqual(asr_row["mode_label"], "ASR-only concurrency")
        self.assertEqual(asr_row["diarization_queue_seconds"]["max"], 0.0)
        self.assertEqual(asr_row["diarization_seconds"]["max"], 0.0)

    def test_concurrency_sweep_records_error_samples_and_requires_diarizer(self):
        with self.assertRaisesRegex(RuntimeError, "loaded diarizer"):
            run_concurrency_sweep(
                Path("dummy.wav"),
                audio_duration=5.0,
                concurrency_levels=[1],
                modes=["end-to-end"],
                requests_per_level=1,
                diarizer=None,
            )

        with patch("scripts.gpu_benchmark.transcribe_cohere_vllm_http", side_effect=OSError("conn refused")):
            res = run_concurrency_sweep(
                Path("dummy.wav"),
                audio_duration=5.0,
                concurrency_levels=[2],
                modes=["asr-only"],
                requests_per_level=3,
                gpu_query_fn=lambda: None,
            )
        row = res["asr-only"][0]
        self.assertEqual(row["failed"], 3)
        self.assertEqual(row["succeeded"], 0)
        self.assertEqual(len(row["error_samples"]), 3)
        self.assertIn("OSError: conn refused", row["error_samples"][0])

    def test_check_env_require_cuda_flag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_diag = Path(tmpdir) / "diag.json"
            with patch(
                "deploy.cuda.check_env.collect_env_report",
                return_value={"cuda_available": False, "gpu_name": None},
            ):
                rc_diag = check_env_main(["--out", str(out_diag)])
                self.assertEqual(rc_diag, 0)
                self.assertFalse(json.loads(out_diag.read_text(encoding="utf-8"))["cuda_available"])

                out_fail = Path(tmpdir) / "fail_req.json"
                rc_fail = check_env_main(["--out", str(out_fail), "--require-cuda"])
                self.assertEqual(rc_fail, 1)
                self.assertTrue(out_fail.is_file())
                self.assertFalse(json.loads(out_fail.read_text(encoding="utf-8"))["cuda_available"])

            out_ok = Path(tmpdir) / "ok_req.json"
            with patch(
                "deploy.cuda.check_env.collect_env_report",
                return_value={"cuda_available": True, "gpu_name": "NVIDIA L4"},
            ):
                rc_ok = check_env_main(["--out", str(out_ok), "--require-cuda"])
                self.assertEqual(rc_ok, 0)
                self.assertEqual(json.loads(out_ok.read_text(encoding="utf-8"))["gpu_name"], "NVIDIA L4")

    def test_gputw_scripts_syntax_and_dry_run_shutdown_flush(self):
        for sh in ("deploy/cuda/run_gputw_benchmark.sh", "deploy/cuda/start_vllm_cohere.sh"):
            chk = subprocess.run(["bash", "-n", str(REPO_ROOT / sh)], capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, msg=chk.stderr)

        with tempfile.TemporaryDirectory() as tmpdir:
            res_dir = Path(tmpdir) / "out"
            hf_dir = Path(tmpdir) / "hf"
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "deploy/cuda/run_gputw_benchmark.sh"), str(res_dir), "echo", "benchmark-ok"],
                cwd="/tmp",
                env={
                    "PATH": "/usr/bin:/bin:/usr/local/bin",
                    "PYTHON_BIN": sys.executable,
                    "HF_HOME": str(hf_dir),
                    "REQUIRE_CUDA": "0",
                    "AUTO_SHUTDOWN": "1",
                    "DRY_RUN_SHUTDOWN": "1",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            status = json.loads((res_dir / "run_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["exit_code"], 0)
            env_check = json.loads((res_dir / "env_check.json").read_text(encoding="utf-8"))
            self.assertIn("cuda_available", env_check)
            log_text = (res_dir / "run.log").read_text(encoding="utf-8")
            self.assertIn("benchmark-ok", log_text)
            self.assertIn("DRY_RUN_SHUTDOWN=1: reports flushed", log_text)

            # Default REQUIRE_CUDA=1 stops before executing command on non-CUDA hosts while preserving diagnostics
            req_dir = Path(tmpdir) / "req_cuda_out"
            hf_req_fail = Path(tmpdir) / "hf_req_fail"
            req_proc = subprocess.run(
                ["bash", "deploy/cuda/run_gputw_benchmark.sh", str(req_dir), "echo", "should-not-run"],
                cwd=str(REPO_ROOT),
                env={
                    "PATH": "/usr/bin:/bin:/usr/local/bin",
                    "PYTHON_BIN": sys.executable,
                    "CUDA_VISIBLE_DEVICES": "",
                    "HF_HOME": str(hf_req_fail),
                    "AUTO_SHUTDOWN": "1",
                    "DRY_RUN_SHUTDOWN": "1",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(req_proc.returncode, 0)
            self.assertFalse(hf_req_fail.exists())
            req_status = json.loads((req_dir / "run_status.json").read_text(encoding="utf-8"))
            self.assertNotEqual(req_status["exit_code"], 0)
            req_env = json.loads((req_dir / "env_check.json").read_text(encoding="utf-8"))
            self.assertFalse(req_env["cuda_available"])
            req_log = (req_dir / "run.log").read_text(encoding="utf-8")
            self.assertNotIn("should-not-run", req_log)

            fail_dir = Path(tmpdir) / "fail_out"
            fail_proc = subprocess.run(
                ["bash", "deploy/cuda/run_gputw_benchmark.sh", str(fail_dir), "bash", "-c", "exit 42"],
                cwd=str(REPO_ROOT),
                env={
                    "PATH": "/usr/bin:/bin:/usr/local/bin",
                    "PYTHON_BIN": sys.executable,
                    "HF_HOME": str(hf_dir),
                    "REQUIRE_CUDA": "0",
                    "AUTO_SHUTDOWN": "1",
                    "DRY_RUN_SHUTDOWN": "1",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(fail_proc.returncode, 42)
            fail_status = json.loads((fail_dir / "run_status.json").read_text(encoding="utf-8"))
            self.assertEqual(fail_status["exit_code"], 42)
            fail_log = (fail_dir / "run.log").read_text(encoding="utf-8")
            self.assertIn("DRY_RUN_SHUTDOWN=1: reports flushed", fail_log)

    def test_start_vllm_cohere_cuda_gate_blocks_docker_and_mkdir_on_cpu(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_dir = Path(tmpdir) / "bin"
            bin_dir.mkdir()
            marker = Path(tmpdir) / "docker_called.log"
            fake_docker = bin_dir / "docker"
            fake_docker.write_text(
                f"#!/usr/bin/env bash\necho \"called $@\" >> \"{marker}\"\nexit 0\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            hf_dir = Path(tmpdir) / "hf_should_not_exist"
            env_out = Path(tmpdir) / "vllm_env_check.json"
            proc = subprocess.run(
                ["bash", "deploy/cuda/start_vllm_cohere.sh"],
                cwd=str(REPO_ROOT),
                env={
                    "PATH": f"{bin_dir}:/usr/bin:/bin:/usr/local/bin",
                    "PYTHON_BIN": sys.executable,
                    "CUDA_VISIBLE_DEVICES": "",
                    "HF_HOME": str(hf_dir),
                    "VLLM_ENV_CHECK_OUT": str(env_out),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertTrue(env_out.is_file())
            self.assertFalse(json.loads(env_out.read_text(encoding="utf-8"))["cuda_available"])
            self.assertFalse(marker.exists(), msg="docker must not run when --require-cuda fails")
            self.assertFalse(hf_dir.exists(), msg="HF_HOME must not be created before CUDA check passes")

    def test_persistent_runner_records_null_when_cuda_or_vllm_revision_unavailable(self):
        fake_asr_out = {
            "text": "你好",
            "words": [{"text": "你", "start": 0.1, "end": 0.2}, {"text": "好", "start": 0.2, "end": 0.3}],
            "asr_seconds": 0.1,
            "alignment_fallbacks": [],
            "asr_non_punct_chars": 2,
        }
        fake_senko_out = {
            "diarization_seconds": 0.05,
            "selected_turns": [{"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"}],
            "senko_version": "0.2.2",
        }

        cuda_runner = PersistentBenchmarkRunner(backend="cohere-2b-cuda-senko", senko_device="cuda")
        with (
            patch(
                "scripts.gpu_benchmark.load_cohere_transformers_cuda",
                return_value=("PROC", SimpleNamespace(), 0.5),
            ),
            patch("scripts.gpu_benchmark.load_senko_diarizer", return_value=("DIAR", "cuda", 0.2)),
            patch("scripts.gpu_benchmark.transcribe_cohere_transformers_cuda", return_value=fake_asr_out),
            patch("scripts.gpu_benchmark.run_senko_diarization", return_value=fake_senko_out),
        ):
            cuda_runner.load()
            cuda_out = cuda_runner.run_once(Path("dummy.wav"), 1.0)
            cuda_runner.close()
        self.assertIsNone(cuda_out["models"]["CohereLabs/cohere-transcribe-2.0"])

        vllm_runner = PersistentBenchmarkRunner(backend="cohere-2b-vllm-senko", senko_device="cuda")
        with (
            patch("scripts.gpu_benchmark.load_senko_diarizer", return_value=("DIAR", "cuda", 0.2)),
            patch("scripts.gpu_benchmark.transcribe_cohere_vllm_http", return_value=fake_asr_out),
            patch("scripts.gpu_benchmark.run_senko_diarization", return_value=fake_senko_out),
        ):
            vllm_runner.load()
            vllm_out = vllm_runner.run_once(Path("dummy.wav"), 1.0)
            vllm_runner.close()
        self.assertIsNone(vllm_out["models"]["CohereLabs/cohere-transcribe-2.0-vllm"])


_NO_SAMPLES = {
    "sample_count": 0,
    "gpu_util_avg_pct": None,
    "gpu_util_p95_pct": None,
    "gpu_util_max_pct": None,
    "vram_used_avg_bytes": None,
    "vram_used_max_bytes": None,
}


class _NoTelemetry:
    """Stand-in for GpuTelemetryMonitor on a machine without nvidia-smi."""

    result = _NO_SAMPLES

    def __init__(self, poll_interval: float = 0.5, query_fn=None) -> None:
        pass

    def start(self) -> None:
        pass

    def stop(self) -> dict:
        return dict(self.result)


def _write_silent_wav(path: Path, *, seconds: float) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * int(seconds * 16000))


def _write_synthetic_gt(path: Path, *, seconds: float, audio_filename: str = "smoke_45s.wav") -> None:
    from src.eval.aishell4 import build_aishell4_gt_payload

    payload = build_aishell4_gt_payload(
        slice_name="synthetic",
        audio_filename=audio_filename,
        duration=seconds,
        turns=[
            {"start": 0.0, "end": seconds / 2, "speaker": "001-M", "text": "你好"},
            {"start": seconds / 2, "end": seconds, "speaker": "002-F", "text": "世界"},
        ],
        session_ids=["SYNTHETIC"],
        channel=0,
        window_start=0.0,
        window_end=seconds,
        synthetic_concat=False,
        purpose="unit_test",
        source_urls={},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class _FakeCudaStack:
    """Offline stand-in for one CUDA backend; records every call and answers with a fixed two-speaker result."""

    def __init__(
        self,
        *,
        asr_devices: tuple[str, ...] = ("cuda:0",),
        senko_device: str | None = None,
        senko_target: str | None = None,
        senko_unknown: bool = False,
        fail_on_call: int | None = None,
    ) -> None:
        self.model = SimpleNamespace(
            config=SimpleNamespace(_commit_hash="a" * 40),
            parameters=lambda: iter([SimpleNamespace(device=d) for d in asr_devices]),
        )
        self.senko_device = senko_device
        self.senko_target = senko_target
        self.senko_unknown = senko_unknown
        self.fail_on_call = fail_on_call
        self.asr_loads: list[tuple[str, bool]] = []
        self.senko_loads: list[str] = []
        self.transcribes: list[tuple[str, str, str]] = []

    def load_asr(self, repo: str, *, local_files_only: bool = False):
        self.asr_loads.append((repo, local_files_only))
        return "PROC", self.model, 1.25

    def load_senko(self, *, device: str, warmup: bool, mer_cos):
        # Like load_senko_diarizer: reports the resolved target; senko_target overrides the resolution,
        # senko_device overrides where it really runs, senko_unknown hides the device.
        target = self.senko_target or resolve_senko_device(device)
        self.senko_loads.append(target)
        diarizer = SimpleNamespace() if self.senko_unknown else SimpleNamespace(device=self.senko_device or target)
        return diarizer, target, 0.35

    def transcribe(self, processor, model, audio: Path, *, transcript_mode: str, language: str):
        # No cohere_guard parameter on purpose: passing the MLX guard here would raise TypeError.
        self.transcribes.append((audio.name, transcript_mode, language))
        if self.fail_on_call == len(self.transcribes):
            raise RuntimeError("CUDA out of memory")
        return {
            "text": "你好好世界",
            "words": [
                {"text": "你", "start": 0.1, "end": 0.4},
                {"text": "好", "start": 0.4, "end": 0.6},
                {"text": "好", "start": 0.6, "end": 0.9},
                {"text": "世", "start": 1.0, "end": 1.4},
                {"text": "界", "start": 1.4, "end": 1.8},
            ],
            "asr_seconds": 0.5,
            "alignment_fallbacks": [],
            "asr_non_punct_chars": 5,
        }

    def senko(self, diarizer, audio: Path, *, segments_mode: str):
        return {
            "diarization_seconds": 0.25,
            "selected_turns": [
                {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
                {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_01"},
            ],
            "senko_version": "0.2.2",
        }


CUDA_BACKENDS = (
    ("cohere-2b-cuda-senko", "CohereLabs/cohere-transcribe-2.0"),
    ("cohere-nano-cuda-senko", "CohereLabs/cohere-transcribe-2.0-nano"),
)


def _run_cli(argv: list[str], stack: _FakeCudaStack, *, vram, telemetry) -> bool:
    """Run scripts/gpu_benchmark.py's real main() with stand-in weights; True when the YAML let it go online."""
    monitor = type("_Monitor", (_NoTelemetry,), {"result": telemetry})
    with (
            patch.object(sys, "argv", ["gpu_benchmark.py", *argv]),
            patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}),
            patch("scripts.gpu_benchmark.load_cohere_transformers_cuda", new=stack.load_asr),
            patch("scripts.gpu_benchmark.load_senko_diarizer", new=stack.load_senko),
            patch("scripts.gpu_benchmark.transcribe_cohere_transformers_cuda", new=stack.transcribe),
            patch("scripts.gpu_benchmark.run_senko_diarization", new=stack.senko),
            patch("scripts.gpu_benchmark.GpuTelemetryMonitor", monitor),
            patch("scripts.gpu_benchmark._read_cuda_peak_vram", return_value=vram),
            contextlib.redirect_stdout(io.StringIO()),
        ):
        gpu_benchmark_main()
        return "HF_HUB_OFFLINE" not in os.environ


def _group_argv(backend: str, audio: Path, gt: Path, out: Path) -> list[str]:
    """The benchmark command the notebook's Step 4 runs for one group, through the real CLI."""
    return [
        "--config", str(REPO_ROOT / "configs/cuda_default.yaml"),
        "--backend", backend,
        "--audio", str(audio),
        "--gt", str(gt),
        "--warmup-runs", "1",
        "--measure-runs", "3",
        "--save-predictions",
        "--out", str(out),
    ]


def _rewrite_json(path: Path, change) -> None:
    """Replace a JSON file with change(payload); a string result is written as is, for deliberately broken files."""
    changed = change(json.loads(path.read_text(encoding="utf-8")))
    path.write_text(changed if isinstance(changed, str) else json.dumps(changed), encoding="utf-8")


def _step5_sandbox(root: Path, *, slices: tuple[str, ...] = ("smoke_45s",)) -> tuple[Path, Path]:
    """A stand-in for /content that Step 5 needs: the repo's scripts, src, deploy, configs, the slices
    (WAV, GT, and published manifest.json), and under p003b one group per (backend, slice) written by the
    real CLI with stand-in weights. Returns (repo, results)."""
    from scripts.prepare_aishell4 import sha256_file

    repo = root / "content" / "ASR"
    shutil.copytree(REPO_ROOT / "scripts", repo / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO_ROOT / "deploy", repo / "deploy", ignore=shutil.ignore_patterns("__pycache__"))
    for folder in ("src", "configs"):
        (repo / folder).symlink_to(REPO_ROOT / folder)
    data = repo / "data" / "public" / "aishell4"
    results = root / "content" / "p003b"
    manifest_entries: list[dict] = []
    seen_slices: set[str] = set()
    for backend, slice_name in BENCHMARK_GROUPS:
        if slice_name not in slices:
            continue
        audio = data / "audio" / f"{slice_name}.wav"
        gt = data / "gt" / f"{slice_name}_gt.json"
        if slice_name not in seen_slices:
            _write_silent_wav(audio, seconds=2.0)
            _write_synthetic_gt(gt, seconds=2.0, audio_filename=audio.name)
            manifest_entries.append(
                {
                    "slice_name": slice_name,
                    "wav_relpath": f"data/public/aishell4/audio/{audio.name}",
                    "wav_sha256": sha256_file(audio),
                    "gt_relpath": f"data/public/aishell4/gt/{gt.name}",
                    "gt_sha256": sha256_file(gt),
                    "audio_seconds": 2.0,
                }
            )
            seen_slices.add(slice_name)
        out = results / group_name(backend, slice_name) / "summary.json"
        _run_cli(_group_argv(backend, audio, gt, out), _FakeCudaStack(), vram=(None, None), telemetry=_NO_SAMPLES)
    (data / "manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (data / "manifest.json").write_text(json.dumps({"slices": manifest_entries}), encoding="utf-8")
    return repo, results


STEP5_RUNNER = """import pathlib, sys, types
fake = types.ModuleType("google.colab")
fake.download = lambda p: pathlib.Path(sys.argv[2]).open("a").write(p + "\\n")
fake.files = fake
pkg = types.ModuleType("google")
pkg.colab = fake
sys.modules["google"] = pkg
sys.modules["google.colab"] = fake
exec(compile(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"), "cell", "exec"))
"""


def _run_step5(root: Path) -> tuple[subprocess.CompletedProcess, str]:
    """Run the Step 5 cell against a sandbox; returns the process and what it asked Colab to download."""
    cell = root / "cell5.py"
    cell.write_text(_code_cell_sources()[5].replace("/content", str(root / "content")), encoding="utf-8")
    runner = root / "run_cell.py"
    runner.write_text(STEP5_RUNNER, encoding="utf-8")
    downloads = root / "downloads.txt"
    downloads.unlink(missing_ok=True)
    proc = subprocess.run(
        [sys.executable, "-B", str(runner), str(cell), str(downloads)],
        cwd=str(root), capture_output=True, text=True, check=False,
    )
    return proc, downloads.read_text(encoding="utf-8") if downloads.exists() else ""


class TestL4PreflightOfflineRuns(unittest.TestCase):
    """The two CUDA backends through the real CLI with mocked weights; nothing here is a hardware number."""

    def _run_gpu_benchmark(self, argv: list[str], stack: _FakeCudaStack, *, vram, telemetry) -> bool:
        return _run_cli(argv, stack, vram=vram, telemetry=telemetry)

    def _group_argv(self, root: Path, backend: str, out: Path) -> list[str]:
        return _group_argv(backend, root / "smoke_45s.wav", root / "smoke_45s_gt.json", out)

    def test_cuda_backends_run_through_the_real_cli_and_score_with_the_official_scorer(self):
        from scripts.score import main as score_main

        for backend, repo in CUDA_BACKENDS:
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                _write_silent_wav(root / "smoke_45s.wav", seconds=2.0)
                _write_synthetic_gt(root / "smoke_45s_gt.json", seconds=2.0)
                stack = _FakeCudaStack()
                out = root / "group" / "summary.json"
                argv = self._group_argv(root, backend, out) + ["--gpu-hourly-cost", "12.0"]
                online = self._run_gpu_benchmark(
                    argv, stack, vram=(3 * 1024**3, "torch_max_memory_allocated"), telemetry=_NO_SAMPLES
                )

                # cuda_default.yaml allows downloads, which is why the notebook commands carry no --allow-online.
                self.assertTrue(online)
                self.assertEqual(stack.asr_loads, [(repo, False)])
                self.assertEqual(stack.senko_loads, ["cuda"])
                # One load, then one warmup and three measured passes through the same weights.
                self.assertEqual(len(stack.transcribes), 4)
                self.assertEqual([t[1:] for t in stack.transcribes], [("clean", "zh")] * 4)

                summary = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(summary["backend"], backend)
                self.assertEqual(summary["models"], {repo: "a" * 40, "senko": "0.2.2"})
                self.assertEqual(summary["cold_start"]["model_load_seconds"], 1.6)
                self.assertIsNotNone(summary["cold_start"]["first_inference_processing_seconds"])
                self.assertEqual(summary["audio"], "smoke_45s.wav")
                self.assertEqual(summary["audio_seconds"], 2.0)
                self.assertEqual(
                    summary["devices"],
                    {
                        "asr_parameter_devices": ["cuda:0"],
                        "senko_device_requested": "cuda",
                        "senko_device_used": "cuda",
                        "senko_device_actual": "cuda",
                    },
                )
                self.assertEqual(summary["resources"]["peak_vram_bytes"], 3 * 1024**3)
                self.assertEqual(summary["resources"]["peak_vram_source"], "torch_max_memory_allocated")

                warm = summary["warm_inference"]
                self.assertEqual(warm["runs"], 3)
                runs = warm["per_run"]
                self.assertEqual([r["run"] for r in runs], [1, 2, 3])
                self.assertEqual([r["prediction_file"] for r in runs], [f"summary.run{i}.json" for i in (1, 2, 3)])
                # RTF divides each run's processing seconds (ASR + diarization + alignment) by the audio seconds.
                for r in runs:
                    self.assertAlmostEqual(r["rtf"], r["processing_seconds"] / 2.0, places=4)
                    self.assertGreaterEqual(r["end_to_end_seconds"], 0.0)
                mean_proc = sum(r["processing_seconds"] for r in runs) / 3
                self.assertAlmostEqual(warm["rtf"], mean_proc / 2.0, places=3)
                self.assertAlmostEqual(warm["processing_seconds"]["mean"], mean_proc, places=3)
                # Cost fields: audio hours per wall hour from the mean processing time, then NT$ per audio hour.
                self.assertAlmostEqual(warm["audio_hours_per_wall_hour"], 2.0 / mean_proc, places=3)
                self.assertAlmostEqual(warm["cost_per_audio_hour"], 12.0 / (2.0 / mean_proc), places=3)
                self.assertEqual((warm["gpu_hourly_cost"], warm["currency"]), (12.0, "TWD"))
                self.assertEqual(summary["accuracy"]["measured_run"], 3)

                config = summary["provenance"]["effective_config"]
                self.assertTrue(config["allow_online"])
                self.assertEqual(config["senko_device"], "cuda")
                self.assertEqual(summary["provenance"]["model_revisions"][repo], "a" * 40)
                self.assertEqual(summary["provenance"]["runtime_versions"]["python"], platform.python_version())

                predictions = []
                for i in (1, 2, 3):
                    pred_path = out.parent / f"summary.run{i}.json"
                    pred = json.loads(pred_path.read_text(encoding="utf-8"))
                    self.assertEqual((pred["backend"], pred["audio"], pred["measured_run"]), (backend, "smoke_45s.wav", i))
                    self.assertEqual(pred["rtf"], pred["processing_seconds"] / 2.0)
                    self.assertEqual(pred["senko_device_used"], "cuda")
                    self.assertNotIn("cohere_guard", pred)
                    predictions.append(pred_path)

                # The official scorer accepts the saved files and reports every number the comparison needs.
                score_out = out.parent / "score.json"
                with (
                    patch.object(
                        sys,
                        "argv",
                        ["score.py", str(root / "smoke_45s_gt.json"), *map(str, predictions), "--collar", "0.25", "--out", str(score_out)],
                    ),
                    contextlib.redirect_stdout(io.StringIO()) as table,
                ):
                    score_main()
                scored = json.loads(score_out.read_text(encoding="utf-8"))
                self.assertEqual([r["file"] for r in scored["results"]], [p.name for p in predictions])
                self.assertEqual(summary["accuracy"]["cer"], scored["results"][-1]["cer"]["cer"])
                for row, pred_path in zip(scored["results"], predictions):
                    pred = json.loads(pred_path.read_text(encoding="utf-8"))
                    self.assertEqual(row["backend"], backend)
                    self.assertEqual(row["rtf"], round(pred["rtf"], 4))
                    self.assertEqual(row["cer"]["ref_chars"], 4)
                    self.assertEqual(row["cer"]["insertions"], 1)
                    self.assertEqual((row["cer"]["substitutions"], row["cer"]["deletions"]), (0, 0))
                    self.assertAlmostEqual(row["cer"]["cer"], 0.25)
                    self.assertAlmostEqual(row["cpcer"]["cpcer"], 0.25)
                    self.assertEqual(row["der_collar"]["der"], 0.0)
                    # Strict DER: the turns span 0.1-0.9 s and 1.0-1.8 s, so 0.4 s of the 2.0 s reference is missed.
                    self.assertEqual(row["der_strict"]["der"], 0.2)
                    self.assertEqual((row["der_strict"]["missed_rate"], row["der_strict"]["false_alarm_rate"]), (0.2, 0.0))
                    self.assertEqual((row["ref_speakers"], row["hyp_speakers"]), (2, 2))
                self.assertIn("| `summary.run1.json` |", table.getvalue())

    def test_cuda_cohere_guard_forwards_and_records_telemetry(self):
        from src.asr.cohere_guard import GuardThresholds

        seen_guards: list[object] = []

        def fake_transcribe(processor, model, audio: Path, *, transcript_mode: str, language: str, cohere_guard=None):
            seen_guards.append(cohere_guard)
            return {
                "text": "你好好世界",
                "words": [
                    {"text": "你", "start": 0.1, "end": 0.4},
                    {"text": "好", "start": 0.4, "end": 0.6},
                    {"text": "好", "start": 0.6, "end": 0.9},
                    {"text": "世", "start": 1.0, "end": 1.4},
                    {"text": "界", "start": 1.4, "end": 1.8},
                ],
                "asr_seconds": 0.5,
                "alignment_fallbacks": [],
                "asr_non_punct_chars": 5,
                "cohere_guard": {
                    "thresholds": {},
                    "chunks": {"count": 1, "token_budget_reached": 0, "ctc_fallbacks": 0},
                    "counts": {"triggered": 1, "adopted": 1, "reverted": 0},
                    "seconds": {"rerun_adopted": 0.1, "rerun_discarded": 0.0, "rerun_total": 0.1, "guard_overhead": 0.01, "guard_total": 0.11},
                    "windows": [],
                },
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_silent_wav(root / "smoke_45s.wav", seconds=2.0)
            _write_synthetic_gt(root / "smoke_45s_gt.json", seconds=2.0)
            stack = _FakeCudaStack()
            stack.transcribe = fake_transcribe  # type: ignore[method-assign]
            out = root / "group" / "summary.json"
            argv = self._group_argv(root, "cohere-2b-cuda-senko", out) + [
                "--warmup-runs", "0",
                "--measure-runs", "1",
                "--cohere-guard",
                "--cohere-guard-max-phrase-repeat", "5",
            ]
            self._run_gpu_benchmark(argv, stack, vram=(1024**3, "torch_max_memory_allocated"), telemetry=_NO_SAMPLES)

            self.assertEqual(len(seen_guards), 1)
            self.assertEqual(seen_guards[0], GuardThresholds(max_phrase_repeat=5))
            summary = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(summary["provenance"]["effective_config"]["cohere_guard"])
            self.assertEqual(summary["provenance"]["effective_config"]["cohere_guard_max_phrase_repeat"], 5)
            self.assertEqual(summary["cohere_guard"]["chunks"]["count"], 1)
            self.assertEqual(summary["cohere_guard"]["counts"]["adopted"], 1)
            pred = json.loads((out.parent / "summary.run1.json").read_text(encoding="utf-8"))
            self.assertEqual(pred["cohere_guard"]["counts"]["adopted"], 1)

    def test_hybrid_cohere_guard_forwarding_in_runner(self):
        from scripts.gpu_benchmark import PersistentBenchmarkRunner
        from src.asr.cohere_guard import GuardThresholds

        seen: list[object] = []

        def fake_hybrid(audio: Path, **kwargs):
            seen.append(kwargs.get("cohere_guard"))
            return {"processing_seconds": 0.4, "models": {}, "cohere_guard": {"counts": {"adopted": 0}}}

        runner = PersistentBenchmarkRunner(
            backend="hybrid-cohere-vibevoice",
            cohere_guard=GuardThresholds(max_same_char_run=8),
        )
        with patch("scripts.gpu_benchmark.run_hybrid_cohere_vibevoice", side_effect=fake_hybrid):
            out = runner.run_once(Path("clip.wav"), 4.0)
        self.assertEqual(seen, [GuardThresholds(max_same_char_run=8)])
        self.assertIn("cohere_guard", out)

    def test_without_predictions_or_cost_flags_the_cli_keeps_its_old_output_shape(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_silent_wav(root / "smoke_45s.wav", seconds=2.0)
            _write_synthetic_gt(root / "smoke_45s_gt.json", seconds=2.0)
            out = root / "summary.json"
            argv = [
                "--backend", "cohere-nano-cuda-senko",
                "--audio", str(root / "smoke_45s.wav"),
                "--gt", str(root / "smoke_45s_gt.json"),
                "--senko-device", "cuda",
                "--warmup-runs", "1",
                "--measure-runs", "2",
                "--out", str(out),
            ]
            self._run_gpu_benchmark(argv, _FakeCudaStack(), vram=(None, None), telemetry=_NO_SAMPLES)
            summary = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(p.name for p in root.iterdir()), ["smoke_45s.wav", "smoke_45s_gt.json", "summary.json"]
            )
            self.assertEqual(summary["warm_inference"]["runs"], 2)
            self.assertEqual([r["prediction_file"] for r in summary["warm_inference"]["per_run"]], [None, None])
            self.assertIsNone(summary["warm_inference"]["cost_per_audio_hour"])
            self.assertIsNone(summary["warm_inference"]["gpu_hourly_cost"])
            self.assertIsNone(summary["resources"]["peak_vram_bytes"])
            self.assertIsNone(summary["resources"]["peak_vram_source"])
            self.assertFalse(summary["provenance"]["effective_config"]["allow_online"])

    def test_cuda_backend_stops_before_any_inference_when_weights_are_not_on_the_gpu(self):
        cases = {
            "cpu_offload": (dict(asr_devices=("cuda:0", "cpu")), "offloaded to \\['cpu'\\]"),
            "unreadable_asr_devices": (dict(asr_devices=()), "ASR parameter devices could not be read"),
            "senko_on_cpu": (dict(senko_device="cpu"), "Senko runs on 'cpu'"),
        }
        for label, (kwargs, message) in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                _write_silent_wav(root / "smoke_45s.wav", seconds=2.0)
                _write_synthetic_gt(root / "smoke_45s_gt.json", seconds=2.0)
                stack = _FakeCudaStack(**kwargs)
                out = root / "group" / "summary.json"
                with self.assertRaisesRegex(RuntimeError, f"cohere-nano-cuda-senko is not running on the GPU: .*{message}"):
                    self._run_gpu_benchmark(
                        self._group_argv(root, "cohere-nano-cuda-senko", out), stack, vram=(None, None), telemetry=_NO_SAMPLES
                    )
                # Loaded, then stopped: no inference, no summary, no prediction that could pass as a result.
                self.assertEqual(len(stack.asr_loads), 1)
                self.assertEqual(stack.transcribes, [])
                self.assertFalse(out.parent.exists())

    def test_cuda_backends_need_senko_on_cuda_whatever_was_requested(self):
        on_gpu = {"asr_parameter_devices": ["cuda:0"]}
        reports = [
            ({"senko_device_requested": "cuda", "senko_device_used": "cuda", "senko_device_actual": "cuda"}, []),
            ({"senko_device_requested": "cuda", "senko_device_used": "cpu", "senko_device_actual": "cpu"},
             ["Senko runs on 'cpu' (requested 'cuda', used 'cpu'), not on CUDA"]),
            ({"senko_device_requested": "auto", "senko_device_used": "cpu", "senko_device_actual": "cpu"},
             ["Senko runs on 'cpu' (requested 'auto', used 'cpu'), not on CUDA"]),
            ({"senko_device_requested": "cpu", "senko_device_used": "cpu", "senko_device_actual": "cpu"},
             ["Senko runs on 'cpu' (requested 'cpu', used 'cpu'), not on CUDA"]),
            ({"senko_device_requested": "cuda", "senko_device_used": "cuda", "senko_device_actual": "coreml"},
             ["Senko runs on 'coreml' (requested 'cuda', used 'cuda'), not on CUDA"]),
            ({"senko_device_requested": "cuda", "senko_device_used": "cuda", "senko_device_actual": None},
             ["Senko device could not be read"]),
        ]
        for device in ("cuda:0", "cuda:12", "cuda-invalid", "cuda:", "cuda:-1", "cuda:0x"):
            with self.subTest(device=device):
                report = {**on_gpu, **reports[0][0], "senko_device_actual": device}
                self.assertEqual(bool(find_cuda_device_fallbacks(report)), device not in ("cuda:0", "cuda:12"))
        for report, expected in reports:
            with self.subTest(report=report):
                self.assertEqual(find_cuda_device_fallbacks({**on_gpu, **report}), expected)
        self.assertEqual(
            find_cuda_device_fallbacks({**on_gpu, **reports[1][0], "asr_parameter_devices": ["cuda:0", "cpu"]}),
            ["ASR weights are offloaded to ['cpu']", *reports[1][1]],
        )

        cases = {
            "requested cuda, loader reports cpu and Senko runs on cpu": ([], dict(senko_target="cpu", senko_device="cpu")),
            "auto resolved to cpu": (["--senko-device", "auto"], dict(senko_target="cpu", senko_device="cpu")),
            "explicit cpu": (["--senko-device", "cpu"], dict()),
            "device unknown": (["--senko-device", "cuda"], dict(senko_unknown=True)),
        }
        for label, (extra_argv, kwargs) in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                _write_silent_wav(root / "smoke_45s.wav", seconds=2.0)
                _write_synthetic_gt(root / "smoke_45s_gt.json", seconds=2.0)
                stack = _FakeCudaStack(**kwargs)
                out = root / "group" / "summary.json"
                # _group_argv sets no --senko-device, so the request comes from cuda_default.yaml (cuda).
                argv = self._group_argv(root, "cohere-2b-cuda-senko", out) + extra_argv
                with self.assertRaisesRegex(RuntimeError, "cohere-2b-cuda-senko is not running on the GPU: Senko"):
                    self._run_gpu_benchmark(argv, stack, vram=(None, None), telemetry=_NO_SAMPLES)
                self.assertEqual(len(stack.asr_loads), 1)
                self.assertEqual(stack.transcribes, [])
                self.assertFalse(out.parent.exists())

    def test_a_failed_measured_run_leaves_no_summary_and_no_predictions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_silent_wav(root / "smoke_45s.wav", seconds=2.0)
            _write_synthetic_gt(root / "smoke_45s_gt.json", seconds=2.0)
            stack = _FakeCudaStack(fail_on_call=4)  # warmup and two measured passes succeed, the third fails
            out = root / "group" / "summary.json"
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                self._run_gpu_benchmark(
                    self._group_argv(root, "cohere-2b-cuda-senko", out), stack, vram=(None, None), telemetry=_NO_SAMPLES
                )
            self.assertEqual(len(stack.transcribes), 4)
            self.assertFalse(out.parent.exists())

    def test_cli_rejects_a_gt_built_for_another_clip_before_loading_models(self):
        cases = {
            "other_audio": dict(seconds=2.0, audio_filename="short_4m.wav"),
            "other_duration": dict(seconds=3.0),
        }
        for label, gt_kwargs in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                _write_silent_wav(root / "smoke_45s.wav", seconds=2.0)
                _write_synthetic_gt(root / "smoke_45s_gt.json", **gt_kwargs)
                stack = _FakeCudaStack()
                out = root / "summary.json"
                with (
                    self.assertRaises(SystemExit) as ctx,
                    contextlib.redirect_stderr(io.StringIO()) as err,
                ):
                    self._run_gpu_benchmark(
                        self._group_argv(root, "cohere-2b-cuda-senko", out), stack, vram=(None, None), telemetry=_NO_SAMPLES
                    )
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("GT was built for 'short_4m.wav'" if label == "other_audio" else "GT covers 3.0s", err.getvalue())
                self.assertEqual(stack.asr_loads, [])
                self.assertFalse(out.exists())

    def test_peak_vram_falls_back_to_nvidia_smi_and_names_its_source(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_silent_wav(root / "smoke_45s.wav", seconds=2.0)
            out = root / "summary.json"
            argv = [
                "--backend", "cohere-2b-cuda-senko",
                "--senko-device", "cuda",
                "--audio", str(root / "smoke_45s.wav"),
                "--out", str(out),
            ]
            telemetry = {**_NO_SAMPLES, "sample_count": 7, "vram_used_max_bytes": 111}
            self._run_gpu_benchmark(argv, _FakeCudaStack(), vram=(None, None), telemetry=telemetry)
            resources = json.loads(out.read_text(encoding="utf-8"))["resources"]
            self.assertEqual((resources["peak_vram_bytes"], resources["peak_vram_source"]), (111, "nvidia_smi_telemetry_max"))
            self.assertEqual(resources["gpu_telemetry"]["sample_count"], 7)

            self._run_gpu_benchmark(argv, _FakeCudaStack(), vram=(0, "torch_max_memory_allocated"), telemetry=telemetry)
            resources = json.loads(out.read_text())["resources"]
            self.assertEqual((resources["peak_vram_bytes"], resources["peak_vram_source"]), (111, "nvidia_smi_telemetry_max"))
            out.unlink()
            self._run_gpu_benchmark(argv, _FakeCudaStack(), vram=(None, None), telemetry=_NO_SAMPLES)
            resources = json.loads(out.read_text(encoding="utf-8"))["resources"]
            self.assertEqual((resources["peak_vram_bytes"], resources["peak_vram_source"]), (None, None))

    def test_peak_vram_reader_prefers_the_torch_allocator(self):
        import torch

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "max_memory_allocated", return_value=123),
        ):
            self.assertEqual(_read_cuda_peak_vram(), (123, "torch_max_memory_allocated"))
        snapshot = {"gpu_utilization_pct": 1.0, "memory_used_bytes": 456}
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch("scripts.gpu_benchmark._query_nvidia_smi_snapshot", return_value=snapshot),
        ):
            self.assertEqual(_read_cuda_peak_vram(), (456, "nvidia_smi_snapshot"))
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch("scripts.gpu_benchmark._query_nvidia_smi_snapshot", return_value=None),
        ):
            self.assertEqual(_read_cuda_peak_vram(), (None, None))

    def test_cuda_path_keeps_repetition_guard_opt_in_and_off_by_default(self):
        import inspect

        from src.asr.cohere_vllm import transcribe_cohere_transformers_cuda

        param = inspect.signature(transcribe_cohere_transformers_cuda).parameters["cohere_guard"]
        self.assertIsNone(param.default)
        for argv_cell in _code_cell_sources():
            self.assertNotIn("cohere-guard", argv_cell)

    def test_check_env_require_gpu_model_gate(self):
        cases = [
            ({"cuda_available": True, "gpu_name": "NVIDIA L4"}, "NVIDIA L4", 0),
            ({"cuda_available": True, "gpu_name": "NVIDIA L4"}, " nvidia l4 ", 0),
            ({"cuda_available": True, "gpu_name": "Tesla T4"}, "NVIDIA L4", 1),
            ({"cuda_available": True, "gpu_name": "NVIDIA L4"}, "Tesla T4", 1),
            ({"cuda_available": True, "gpu_name": "NVIDIA A100-SXM4-40GB"}, "NVIDIA L4", 1),
            ({"cuda_available": False, "gpu_name": None}, "NVIDIA L4", 1),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for report, required, expected_rc in cases:
                with self.subTest(gpu=report["gpu_name"], required=required):
                    out = Path(tmpdir) / "env_check.json"
                    with (
                        patch("deploy.cuda.check_env.collect_env_report", return_value=report),
                        contextlib.redirect_stdout(io.StringIO()),
                        contextlib.redirect_stderr(io.StringIO()) as err,
                    ):
                        rc = check_env_main(["--out", str(out), "--require-gpu", required])
                    self.assertEqual(rc, expected_rc)
                    # Diagnostics are saved whatever the verdict.
                    self.assertEqual(json.loads(out.read_text(encoding="utf-8")), report)
                    self.assertEqual(err.getvalue().startswith("ERROR:"), expected_rc == 1)

    def test_env_report_records_python_and_the_commit_of_git_installed_packages(self):
        with (
            patch("deploy.cuda.check_env._vcs_commit", side_effect=lambda name: {"transformers": "b" * 40, "senko": "c" * 40}[name]) as commit,
            patch("deploy.cuda.check_env._nvidia_smi_info", return_value=None),
        ):
            report = collect_env_report()
        self.assertEqual(report["package_commits"], {"transformers": "b" * 40, "senko": "c" * 40})
        self.assertEqual(report["python_version"], platform.python_version())
        self.assertEqual(sorted(c.args[0] for c in commit.call_args_list), ["senko", "transformers"])

        # Missing or malformed package metadata must not prevent the environment report.
        direct_url = SimpleNamespace(read_text=lambda name: '{"vcs_info": {"commit_id": "' + "b" * 40 + '"}}')
        with patch("deploy.cuda.check_env.importlib.metadata.distribution", return_value=direct_url):
            self.assertEqual(_vcs_commit("transformers"), "b" * 40)
        for kwargs in (
            {"return_value": SimpleNamespace(read_text=lambda name: None)},
            {"return_value": SimpleNamespace(read_text=lambda name: "not json")},
            {"return_value": SimpleNamespace(read_text=lambda name: '{"dir_info": {}}')},
            {"return_value": SimpleNamespace(read_text=lambda name: "[1, 2]")},  # JSON, but not an object
            {"side_effect": importlib.metadata.PackageNotFoundError("transformers")},
            {"side_effect": OSError("direct_url.json unreadable")},
            {"return_value": SimpleNamespace(read_text=lambda name: b"\xff".decode("utf-8"))},
            {"return_value": SimpleNamespace(read_text=lambda name: '{"vcs_info": {"commit_id": true}}')},
            {"return_value": SimpleNamespace(read_text=lambda name: '{"vcs_info": {"commit_id": "  "}}')},
        ):
            with self.subTest(kwargs=list(kwargs)), patch(
                "deploy.cuda.check_env.importlib.metadata.distribution", **kwargs
            ):
                self.assertIsNone(_vcs_commit("transformers"))

    def test_notebook_step5_scores_the_files_the_summary_names_and_packs_one_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, results = _step5_sandbox(root)
            proc, downloads = _run_step5(root)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            for backend, _ in CUDA_BACKENDS:
                group = results / group_name(backend, "smoke_45s")
                scored = json.loads((group / "score.json").read_text(encoding="utf-8"))
                self.assertEqual([r["file"] for r in scored["results"]], ["summary.run1.json", "summary.run2.json", "summary.run3.json"])
                self.assertEqual({r["backend"] for r in scored["results"]}, {backend})
                self.assertTrue(all(r["cer"]["insertions"] == 1 for r in scored["results"]))
                self.assertIn(f"{group.name}: backend={backend}", proc.stdout)
            self.assertIn("run 3: rtf=", proc.stdout)
            archive = root / "content" / "p003b_results.tar.gz"
            with tarfile.open(archive, "r:gz") as tf:
                names = tf.getnames()
            self.assertIn("p003b/nano-cuda-senko_smoke_45s/score.json", names)
            self.assertIn("p003b/2b-cuda-senko_smoke_45s/summary.run2.json", names)
            self.assertEqual(downloads.strip(), str(archive))

    def test_notebook_step5_scores_finished_groups_only_and_scores_again_on_request(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _, results = _step5_sandbox(root, slices=("smoke_45s", "short_4m", "overlap_3m"))
            # Mid-run state: overlap_3m has not run, one group keeps only the log of a failed attempt, and the
            # two pause markers of Step 4 sit next to the groups.
            shutil.rmtree(results / group_name("cohere-nano-cuda-senko", "overlap_3m"))
            shutil.rmtree(results / group_name("cohere-2b-cuda-senko", "overlap_3m"))
            failed = results / group_name("cohere-2b-cuda-senko", "overlap_3m")
            failed.mkdir()
            (failed / "run.log").write_text("CUDA out of memory\n", encoding="utf-8")
            for marker in ("continue_after_smoke_45s", "continue_after_short_4m"):
                (results / marker).touch()

            proc, downloads = _run_step5(root)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Not finished, not scored: 2b-cuda-senko_overlap_3m", proc.stdout)
            scores = sorted(results.glob("*/score.json"))
            self.assertEqual(len(scores), 4)
            self.assertFalse((failed / "score.json").exists())
            archive = root / "content" / "p003b_results.tar.gz"
            with tarfile.open(archive, "r:gz") as tf:
                names = tf.getnames()
            self.assertIn("p003b/nano-cuda-senko_short_4m/score.json", names)
            self.assertIn("p003b/continue_after_smoke_45s", names)
            self.assertEqual(downloads.strip(), str(archive))

            # Step 5 may be re-run at any pause: a finished group is scored again with the same numbers.
            first = {path: path.read_bytes() for path in scores}
            proc, downloads = _run_step5(root)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual({path: path.read_bytes() for path in results.glob("*/score.json")}, first)

    def test_notebook_step5_refuses_to_score_pack_or_download_an_inconsistent_group(self):
        def per_run(change):
            return lambda d: {**d, "warm_inference": {"per_run": change(d["warm_inference"]["per_run"])}}

        cases = {
            # A prediction swapped in from another slice keeps a valid file name and backend, but not its audio and run.
            "prediction of another audio and run": (
                lambda g: _rewrite_json(g / "summary.run2.json", lambda d: {**d, "audio": "short_4m.wav", "measured_run": 1}),
                ["summary.run2.json has audio='short_4m.wav', expected 'smoke_45s.wav'",
                 "summary.run2.json has measured_run=1, expected 2"],
            ),
            "truncated summary": (
                lambda g: (g / "summary.json").write_text("{", encoding="utf-8"),
                ["summary.json cannot be read"],
            ),
            "prediction file missing": (lambda g: (g / "summary.run2.json").unlink(), ["summary.run2.json is missing"]),
            "prediction files without a summary": (
                lambda g: (g / "summary.json").unlink(),
                ["summary.run1.json exists without summary.json"],
            ),
            "run listed twice": (
                lambda g: _rewrite_json(g / "summary.json", per_run(lambda runs: [runs[0], runs[0], runs[2]])),
                ["measured runs are [1, 1, 3], expected [1, 2, 3]"],
            ),
            "summary names another backend": (
                lambda g: _rewrite_json(g / "summary.json", lambda d: {**d, "backend": "cohere-nano-cuda-senko"}),
                ["summary.json names backend 'cohere-nano-cuda-senko', expected 'cohere-2b-cuda-senko'"],
            ),
            "directory of another name": (
                lambda g: g.rename(g.with_name(f"backup_{g.name}")),
                ["Unexpected entry under"],
            ),
        }
        for label, (break_result, messages) in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                repo, results = _step5_sandbox(root)
                group = results / group_name("cohere-2b-cuda-senko", "smoke_45s")
                break_result(group)
                proc, downloads = _run_step5(root)
                self.assertNotEqual(proc.returncode, 0, msg=proc.stdout)
                named = f"backup_{group.name}" if label == "directory of another name" else group.name
                for message in [f"{named}", *messages]:
                    self.assertIn(message, proc.stderr)
                if label != "directory of another name":
                    self.assertIn(f"{group.name} holds an incomplete or inconsistent result, so nothing was scored or packed", proc.stderr)
                    self.assertIn(f"To run this group again: move {group} out of {results}, then re-run Step 4.", proc.stderr)
                # Nothing was scored before the refusal, and nothing was packed or downloaded.
                self.assertEqual(list(results.rglob("score.json")), [])
                self.assertFalse((root / "content" / "p003b_results.tar.gz").exists())
                self.assertEqual(downloads, "")

    def test_notebook_step5_needs_one_scorer_row_per_prediction(self):
        # A stand-in for scripts/score.py: the real report, with its rows reduced or reordered.
        stub = """import json, pathlib, runpy, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--out") + 1])
sys.argv = ["score.py", *args]
runpy.run_path(str(pathlib.Path(__file__).with_name("_real_score.py")), run_name="__main__")
report = json.loads(out.read_text(encoding="utf-8"))
report["results"] = %s
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n")
"""
        cases = {
            "a row short": ('report["results"][:-1]', "scorer returned 2 row(s) for 3 prediction(s)"),
            "rows in another order": (
                'report["results"][::-1]',
                "scorer returned summary.run3.json (cohere-2b-cuda-senko) for",
            ),
        }
        for label, (rows, message) in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                repo, results = _step5_sandbox(root)
                scorer = repo / "scripts" / "score.py"
                scorer.rename(scorer.with_name("_real_score.py"))
                scorer.write_text(stub % rows, encoding="utf-8")
                proc, downloads = _run_step5(root)
                self.assertNotEqual(proc.returncode, 0, msg=proc.stdout)
                self.assertIn(f"{group_name('cohere-2b-cuda-senko', 'smoke_45s')}: {message}", proc.stderr)
                self.assertFalse((root / "content" / "p003b_results.tar.gz").exists())
                self.assertEqual(downloads, "")

    def test_notebook_step5_stops_when_nothing_has_run_yet(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            shutil.rmtree(root)
            _, results = _step5_sandbox(root)
            shutil.rmtree(results)
            proc, downloads = _run_step5(root)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("No finished group under", proc.stderr)
            self.assertFalse((root / "content" / "p003b_results.tar.gz").exists())


class TestGroupResultChecks(unittest.TestCase):
    """group_status is what Step 4 skips on and Step 5 scores on; the files here are written by hand."""

    backend = "cohere-2b-cuda-senko"
    valid_sha = "1" * 64
    valid_cfg = {"backend": "cohere-2b-cuda-senko", "max_chunks_per_batch": 16, "cuda_dtype": "bfloat16"}
    valid_bundle_sha = "3" * 64
    valid_commit = "a" * 40

    @property
    def valid_cfg_sha(self) -> str:
        from src.eval.provenance import compute_config_sha256

        return compute_config_sha256(self.valid_cfg)

    def _group(self, root: Path) -> Path:
        audio = "smoke_45s.wav"
        group = root / group_name(self.backend, "smoke_45s")
        group.mkdir(parents=True)
        runs = [{"run": n, "prediction_file": f"summary.run{n}.json"} for n in MEASURED_RUNS]
        summary = {
            "backend": self.backend,
            "audio": audio,
            "warm_inference": {"per_run": runs},
            "devices": {
                "asr_parameter_devices": ["cuda:0"],
                "senko_device_requested": "cuda",
                "senko_device_used": "cuda",
                "senko_device_actual": "cuda",
            },
            "provenance": {
                "git_commit": self.valid_commit,
                "bundle_content_sha256": self.valid_bundle_sha,
                "bundle_integrity": "verified",
                "audio_sha256": self.valid_sha,
                "effective_config": dict(self.valid_cfg),
                "config_sha256": self.valid_cfg_sha,
            },
        }
        (group / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        for run in runs:
            prediction = {
                "backend": self.backend,
                "audio": audio,
                "measured_run": run["run"],
                "text": "你好好世界",
                "turns": [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "你好好世界"}],
                "segments": [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "你好好世界"}],
            }
            (group / run["prediction_file"]).write_text(json.dumps(prediction), encoding="utf-8")
        return group

    def status(self, group: Path, **kwargs) -> tuple[str, list[str]]:
        return group_status(group, backend=self.backend, audio="smoke_45s.wav", **kwargs)

    def test_group_names_map_to_the_backend_and_slice_of_the_notebook(self):
        names = [group_name(backend, slice_name) for backend, slice_name in BENCHMARK_GROUPS]
        self.assertEqual(
            names,
            ["nano-cuda-senko_smoke_45s", "2b-cuda-senko_smoke_45s", "nano-cuda-senko_short_4m",
             "2b-cuda-senko_short_4m", "nano-cuda-senko_overlap_3m", "2b-cuda-senko_overlap_3m"],
        )
        self.assertEqual([group_spec(name) for name in names], list(BENCHMARK_GROUPS))
        for name in ("continue_after_smoke_45s", "cohere-2b-cuda-senko_smoke_45s", "2b-cuda-senko_long_60m", "backup_2b-cuda-senko_smoke_45s"):
            with self.subTest(name=name):
                self.assertIsNone(group_spec(name))

    def test_complete_unstarted_and_what_the_real_cli_writes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self.assertEqual(self.status(self._group(root)), ("complete", []))
            # Not run yet: no directory, an empty one, or one holding only the log of a failed attempt.
            self.assertEqual(self.status(root / "never_started"), ("absent", []))
            for leftover in (None, "run.log"):
                empty = root / "empty"
                empty.mkdir(exist_ok=True)
                if leftover:
                    (empty / leftover).touch()
                self.assertEqual(self.status(empty), ("absent", []))

            for backend, _ in CUDA_BACKENDS:
                with self.subTest(backend=backend):
                    inputs = root / "inputs"
                    _write_silent_wav(inputs / "smoke_45s.wav", seconds=2.0)
                    _write_synthetic_gt(inputs / "smoke_45s_gt.json", seconds=2.0)
                    out = root / "run" / group_name(backend, "smoke_45s") / "summary.json"
                    _run_cli(
                        _group_argv(backend, inputs / "smoke_45s.wav", inputs / "smoke_45s_gt.json", out),
                        _FakeCudaStack(), vram=(None, None), telemetry=_NO_SAMPLES,
                    )
                    self.assertEqual(group_status(out.parent, backend=backend, audio="smoke_45s.wav"), ("complete", []))

    def test_incomplete_or_inconsistent_results_are_broken_with_the_reason(self):
        def per_run(change):
            return lambda d: {**d, "warm_inference": {"per_run": change(d["warm_inference"]["per_run"])}}

        group = "g"
        cases = {
            "truncated summary": (lambda g: (g / "summary.json").write_text("{", encoding="utf-8"), "summary.json cannot be read"),
            "summary is not an object": (lambda g: (g / "summary.json").write_text("[]", encoding="utf-8"), "summary.json is not a JSON object"),
            "summary names another audio": (
                lambda g: _rewrite_json(g / "summary.json", lambda d: {**d, "audio": "short_4m.wav"}),
                "summary.json names audio 'short_4m.wav', expected 'smoke_45s.wav'",
            ),
            "summary lists no measured runs": (
                lambda g: _rewrite_json(g / "summary.json", lambda d: {**d, "warm_inference": {}}),
                "summary.json has no warm_inference.per_run list",
            ),
            "a measured run is missing": (
                lambda g: _rewrite_json(g / "summary.json", per_run(lambda runs: runs[:2])),
                "measured runs are [1, 2], expected [1, 2, 3]",
            ),
            "a measured run is listed twice": (
                lambda g: _rewrite_json(g / "summary.json", per_run(lambda runs: [runs[0], runs[0], runs[2]])),
                "measured runs are [1, 1, 3], expected [1, 2, 3]",
            ),
            "a run points at another prediction file": (
                lambda g: _rewrite_json(g / "summary.json", per_run(lambda runs: [runs[0], {**runs[1], "prediction_file": "summary.run1.json"}, runs[2]])),
                "run 2 names prediction file 'summary.run1.json', expected 'summary.run2.json'",
            ),
            "a prediction file is truncated": (lambda g: (g / "summary.run2.json").write_text("{", encoding="utf-8"), "summary.run2.json cannot be read"),
            "a prediction file is not an object": (lambda g: (g / "summary.run2.json").write_text("[]", encoding="utf-8"), "summary.run2.json is not a JSON object"),
            "boolean run id": (
                lambda g: _rewrite_json(g / "summary.run1.json", lambda d: {**d, "measured_run": True}),
                "summary.run1.json has measured_run=True, expected 1",
            ),
            "floating run id": (
                lambda g: _rewrite_json(g / "summary.run2.json", lambda d: {**d, "measured_run": 2.0}),
                "summary.run2.json has measured_run=2.0, expected 2",
            ),
            "a prediction names another backend": (
                lambda g: _rewrite_json(g / "summary.run2.json", lambda d: {**d, "backend": "cohere-nano-cuda-senko"}),
                "summary.run2.json has backend='cohere-nano-cuda-senko', expected 'cohere-2b-cuda-senko'",
            ),
            "prediction files without a summary": (lambda g: (g / "summary.json").unlink(), "summary.run1.json exists without summary.json"),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            for label, (break_result, message) in cases.items():
                with self.subTest(case=label):
                    directory = self._group(Path(tmpdir) / label.replace(" ", "_"))
                    break_result(directory)
                    status, problems = self.status(directory)
                    self.assertEqual(status, "broken")
                    self.assertIn(message, "\n".join(problems))

    def test_p005_03_integrity_checks_reject_fallbacks_bad_shas_and_stripped_predictions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cases = {
                "senko cpu fallback": (
                    lambda g: _rewrite_json(
                        g / "summary.json",
                        lambda d: {**d, "devices": {**d["devices"], "senko_device_actual": "cpu"}},
                    ),
                    {},
                    "Senko runs on 'cpu'",
                ),
                "asr cpu offload": (
                    lambda g: _rewrite_json(
                        g / "summary.json",
                        lambda d: {**d, "devices": {**d["devices"], "asr_parameter_devices": ["cuda:0", "cpu"]}},
                    ),
                    {},
                    "ASR weights are offloaded",
                ),
                "missing devices": (
                    lambda g: _rewrite_json(g / "summary.json", lambda d: {k: v for k, v in d.items() if k != "devices"}),
                    {},
                    "summary.json has no devices object",
                ),
                "invalid audio sha format": (
                    lambda g: _rewrite_json(
                        g / "summary.json",
                        lambda d: {**d, "provenance": {**d["provenance"], "audio_sha256": "wrong"}},
                    ),
                    {},
                    "invalid provenance.audio_sha256",
                ),
                "mismatched expected audio sha": (
                    lambda g: None,
                    {"expected_audio_sha256": "9" * 64},
                    "provenance.audio_sha256=",
                ),
                "mismatched expected config sha": (
                    lambda g: None,
                    {"expected_config_sha256": "8" * 64},
                    "provenance.config_sha256=",
                ),
                "bundle integrity mismatch": (
                    lambda g: _rewrite_json(
                        g / "summary.json",
                        lambda d: {**d, "provenance": {**d["provenance"], "bundle_integrity": "mismatch"}},
                    ),
                    {},
                    "bundle_integrity reports 'mismatch'",
                ),
                "mismatched expected git commit": (
                    lambda g: None,
                    {"expected_git_commit": "f" * 40},
                    "provenance.git_commit=",
                ),
                "mismatched expected bundle content sha": (
                    lambda g: None,
                    {"expected_bundle_content_sha256": "e" * 64},
                    "provenance.bundle_content_sha256=",
                ),
                "stripped prediction missing text turns segments": (
                    lambda g: _rewrite_json(
                        g / "summary.run1.json",
                        lambda d: {"audio": d["audio"], "backend": d["backend"], "measured_run": d["measured_run"]},
                    ),
                    {},
                    "summary.run1.json is missing string field 'text'",
                ),
                "prediction turn with reversed timestamps": (
                    lambda g: _rewrite_json(
                        g / "summary.run2.json",
                        lambda d: {**d, "turns": [{"start": 2.0, "end": 1.0, "speaker": "S0", "text": "a"}]},
                    ),
                    {},
                    "invalid start/end timestamps",
                ),
            }
            for label, (mutate, kwargs, msg) in cases.items():
                with self.subTest(case=label):
                    directory = self._group(root / label.replace(" ", "_"))
                    mutate(directory)
                    status, problems = self.status(directory, **kwargs)
                    self.assertEqual(status, "broken")
                    self.assertIn(msg, "\n".join(problems))

            # Legitimately silent audio prediction passes
            silent_dir = self._group(root / "silent_ok")
            for n in MEASURED_RUNS:
                _rewrite_json(
                    silent_dir / f"summary.run{n}.json",
                    lambda d: {**d, "text": "", "turns": [], "segments": []},
                )
            self.assertEqual(
                self.status(
                    silent_dir,
                    expected_audio_sha256=self.valid_sha,
                    expected_config_sha256=self.valid_cfg_sha,
                    expected_git_commit=self.valid_commit,
                    expected_bundle_content_sha256=self.valid_bundle_sha,
                ),
                ("complete", []),
            )

    def test_p005_01_cli_fails_fast_on_tampered_bundle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_silent_wav(root / "smoke_45s.wav", seconds=2.0)
            out = root / "summary.json"
            argv = [
                "--backend", "cohere-2b-cuda-senko",
                "--senko-device", "cuda",
                "--audio", str(root / "smoke_45s.wav"),
                "--out", str(out),
            ]
            stack = _FakeCudaStack()
            with (
                patch(
                    "scripts.gpu_benchmark.verify_bundle_integrity",
                    return_value={
                        "source": "bundle",
                        "status": "mismatch",
                        "expected_sha256": "a" * 64,
                        "actual_sha256": "b" * 64,
                        "bundle_file_count": 10,
                    },
                ),
                self.assertRaisesRegex(RuntimeError, "Bundle integrity check failed"),
            ):
                _run_cli(argv, stack, vram=(None, None), telemetry=_NO_SAMPLES)
            self.assertEqual(stack.asr_loads, [])
            self.assertFalse(out.exists())


class TestP005GuardStatsAndBatchLimit(unittest.TestCase):
    """P005-04 guard duration statistics and P005-05 --max-chunks-per-batch CLI/YAML wiring."""

    def test_p005_04_guard_duration_mean_across_measured_runs_and_edge_cases(self):
        def _make_transcribe(guard_totals: list[float | None]):
            idx = {"n": 0}

            def fn(processor, model, audio: Path, *, transcript_mode: str, language: str, cohere_guard=None):
                gt = guard_totals[idx["n"]]
                idx["n"] += 1
                res = {
                    "text": "你好",
                    "words": [{"text": "你", "start": 0.1, "end": 0.3}, {"text": "好", "start": 0.3, "end": 0.5}],
                    "asr_seconds": 5.0,
                    "alignment_fallbacks": [],
                    "asr_non_punct_chars": 2,
                }
                if gt is not None:
                    res["cohere_guard"] = {
                        "thresholds": {},
                        "chunks": {"count": 1, "token_budget_reached": 0, "ctc_fallbacks": 0},
                        "counts": {"triggered": 1, "adopted": 1, "reverted": 0},
                        "seconds": {
                            "rerun_adopted": round(gt - 0.1, 4),
                            "rerun_discarded": 0.0,
                            "rerun_total": round(gt - 0.1, 4),
                            "guard_overhead": 0.1,
                            "guard_total": gt,
                        },
                        "windows": [],
                    }
                return res

            return fn

        # 3-run mean excluding warmup (warmup=99.9 must NOT contaminate mean)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_silent_wav(root / "overlap_3m.wav", seconds=2.0)
            stack = _FakeCudaStack()
            # warmup=99.9, measured=[3.3343, 3.3571, 3.3251] -> exact mean = 3.338833... -> 3.3388
            stack.transcribe = _make_transcribe([99.9, 3.3343, 3.3571, 3.3251])  # type: ignore[method-assign]
            out = root / "guard3" / "summary.json"
            argv = [
                "--config", str(REPO_ROOT / "configs/cuda_default.yaml"),
                "--backend", "cohere-2b-cuda-senko",
                "--audio", str(root / "overlap_3m.wav"),
                "--warmup-runs", "1",
                "--measure-runs", "3",
                "--cohere-guard",
                "--out", str(out),
            ]
            _run_cli(argv, stack, vram=(None, None), telemetry=_NO_SAMPLES)
            s = json.loads(out.read_text(encoding="utf-8"))
            gs = s["warm_inference"]["cohere_guard_seconds"]
            self.assertAlmostEqual(gs["mean"], 3.3388, places=4)
            self.assertEqual([r["guard_total_seconds"] for r in s["warm_inference"]["per_run"]], [3.3343, 3.3571, 3.3251])
            self.assertEqual(s["cohere_guard"]["representative_run"], 3)
            self.assertEqual(s["cohere_guard"]["measured_runs_count"], 3)
            self.assertEqual(s["cohere_guard"]["missing_guard_runs"], [])
            self.assertEqual(s["cohere_guard"]["measured_runs_guard_total_seconds"], gs)

        # Single run (runs=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_silent_wav(root / "short_4m.wav", seconds=2.0)
            stack = _FakeCudaStack()
            stack.transcribe = _make_transcribe([3.4575])  # type: ignore[method-assign]
            out = root / "guard1" / "summary.json"
            argv = [
                "--config", str(REPO_ROOT / "configs/cuda_default.yaml"),
                "--backend", "cohere-nano-cuda-senko",
                "--audio", str(root / "short_4m.wav"),
                "--warmup-runs", "0",
                "--measure-runs", "1",
                "--cohere-guard",
                "--out", str(out),
            ]
            _run_cli(argv, stack, vram=(None, None), telemetry=_NO_SAMPLES)
            s = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(s["warm_inference"]["cohere_guard_seconds"]["mean"], 3.4575)
            self.assertEqual(s["cohere_guard"]["measured_runs_count"], 1)

        # Missing guard payload on one run -> None (never zero-filled)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_silent_wav(root / "partial.wav", seconds=2.0)
            stack = _FakeCudaStack()
            stack.transcribe = _make_transcribe([3.1, None, 3.3])  # type: ignore[method-assign]
            out = root / "guard_partial" / "summary.json"
            argv = [
                "--config", str(REPO_ROOT / "configs/cuda_default.yaml"),
                "--backend", "cohere-2b-cuda-senko",
                "--audio", str(root / "partial.wav"),
                "--warmup-runs", "0",
                "--measure-runs", "3",
                "--cohere-guard",
                "--out", str(out),
            ]
            _run_cli(argv, stack, vram=(None, None), telemetry=_NO_SAMPLES)
            s = json.loads(out.read_text(encoding="utf-8"))
            self.assertIsNone(s["warm_inference"]["cohere_guard_seconds"])
            self.assertEqual(s["cohere_guard"]["missing_guard_runs"], [2])
            self.assertEqual(s["cohere_guard"]["measured_runs_count"], 2)

        # Guard OFF -> no cohere_guard keys
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_silent_wav(root / "off.wav", seconds=2.0)
            out = root / "guard_off" / "summary.json"
            argv = [
                "--config", str(REPO_ROOT / "configs/cuda_default.yaml"),
                "--backend", "cohere-2b-cuda-senko",
                "--audio", str(root / "off.wav"),
                "--warmup-runs", "0",
                "--measure-runs", "1",
                "--out", str(out),
            ]
            _run_cli(argv, _FakeCudaStack(), vram=(None, None), telemetry=_NO_SAMPLES)
            s = json.loads(out.read_text(encoding="utf-8"))
            self.assertNotIn("cohere_guard", s)
            self.assertNotIn("cohere_guard_seconds", s["warm_inference"])

    def test_p005_05_max_chunks_per_batch_validation_and_yaml_precedence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            wav = root / "s.wav"
            _write_silent_wav(wav, seconds=2.0)

            bad_cases = [
                (["--backend", "cohere-2b-cuda-senko", "--max-chunks-per-batch", "0"], "positive integer"),
                (["--backend", "cohere-2b-cuda-senko", "--max-chunks-per-batch", "-3"], "positive integer"),
                (["--backend", "cohere-2b-senko", "--max-chunks-per-batch", "16"], "CUDA Transformers backends"),
            ]
            for extra, expected_msg in bad_cases:
                with (
                    self.subTest(extra=extra),
                    self.assertRaises(SystemExit) as ctx,
                    contextlib.redirect_stderr(io.StringIO()) as err,
                ):
                    _run_cli(
                        [*extra, "--audio", str(wav), "--out", str(root / "x.json")],
                        _FakeCudaStack(),
                        vram=(None, None),
                        telemetry=_NO_SAMPLES,
                    )
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn(expected_msg, err.getvalue())

            # Bad YAML values (bool, float, string) rejected
            for label, yaml_text in (
                ("bool", "max_chunks_per_batch: true\n"),
                ("float", "max_chunks_per_batch: 16.5\n"),
                ("str", "max_chunks_per_batch: abc\n"),
            ):
                cfg = root / f"bad_{label}.yaml"
                cfg.write_text(yaml_text, encoding="utf-8")
                with (
                    self.subTest(yaml=label),
                    self.assertRaises(SystemExit) as ctx,
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    _run_cli(
                        ["--config", str(cfg), "--backend", "cohere-2b-cuda-senko", "--audio", str(wav), "--out", str(root / "y.json")],
                        _FakeCudaStack(),
                        vram=(None, None),
                        telemetry=_NO_SAMPLES,
                    )
                self.assertEqual(ctx.exception.code, 2)

            # YAML sets 46; CLI overrides to 16
            cfg = root / "batch.yaml"
            cfg.write_text("senko_device: cuda\nmax_chunks_per_batch: 46\n", encoding="utf-8")
            seen: list[int | None] = []

            def capture(proc, model, audio, *, transcript_mode, language, max_chunks_per_batch=None):
                seen.append(max_chunks_per_batch)
                return {
                    "text": "好",
                    "words": [{"text": "好", "start": 0.1, "end": 0.3}],
                    "asr_seconds": 0.1,
                    "alignment_fallbacks": [],
                    "asr_non_punct_chars": 1,
                }

            out_yaml = root / "yaml.json"
            stack1 = _FakeCudaStack()
            stack1.transcribe = capture  # type: ignore[method-assign]
            _run_cli(
                ["--config", str(cfg), "--backend", "cohere-2b-cuda-senko", "--audio", str(wav), "--warmup-runs", "0", "--measure-runs", "1", "--out", str(out_yaml)],
                stack1,
                vram=(None, None),
                telemetry=_NO_SAMPLES,
            )
            s_yaml = json.loads(out_yaml.read_text(encoding="utf-8"))
            self.assertEqual(seen[-1], 46)
            self.assertEqual(s_yaml["provenance"]["effective_config"]["max_chunks_per_batch"], 46)
            self.assertEqual(s_yaml["provenance"]["effective_config"]["cuda_dtype"], "bfloat16")

            out_cli = root / "cli.json"
            stack2 = _FakeCudaStack()
            stack2.transcribe = capture  # type: ignore[method-assign]
            _run_cli(
                ["--config", str(cfg), "--backend", "cohere-2b-cuda-senko", "--audio", str(wav), "--max-chunks-per-batch", "16", "--warmup-runs", "0", "--measure-runs", "1", "--out", str(out_cli)],
                stack2,
                vram=(None, None),
                telemetry=_NO_SAMPLES,
            )
            s_cli = json.loads(out_cli.read_text(encoding="utf-8"))
            self.assertEqual(s_cli["provenance"]["effective_config"]["max_chunks_per_batch"], 16)
            self.assertNotEqual(s_yaml["provenance"]["config_sha256"], s_cli["provenance"]["config_sha256"])

    def test_p005_05_real_cli_exercises_cuda_micro_batch_sizes_and_offsets(self):
        from unittest.mock import MagicMock

        from src.asr.cohere_vllm import transcribe_cohere_transformers_cuda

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

        scenarios = [
            # (label, total_chunks, batch_limit, guard_on, expected_batches)
            ("boundary_16", 16, 16, False, [16]),
            ("boundary_17", 17, 16, False, [16, 1]),
            ("medium_46_full", 46, 46, True, [46]),
            ("medium_46_mb16", 46, 16, True, [16, 16, 14]),
            ("long_111_mb16_off", 111, 16, False, [16, 16, 16, 16, 16, 16, 15]),
            ("long_111_mb16_on", 111, 16, True, [16, 16, 16, 16, 16, 16, 15]),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            wav = root / "multi.wav"
            _write_silent_wav(wav, seconds=2.0)

            for label, total_chunks, batch_limit, guard_on, expected_batches in scenarios:
                with self.subTest(case=label):
                    recorded_batches: list[int] = []
                    seq_counter = {"n": 0}
                    fake_torch = SimpleNamespace(
                        __version__="0.0.0",
                        version=SimpleNamespace(cuda=None),
                        inference_mode=MagicMock(
                            return_value=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False)
                        ),
                        cuda=SimpleNamespace(is_available=lambda: False),
                    )
                    fake_model = SimpleNamespace(
                        device="cuda:0",
                        dtype="bfloat16",
                        config=SimpleNamespace(eos_token_id=2, _commit_hash="c" * 40),
                        generation_config=SimpleNamespace(max_length=512, max_new_tokens=None),
                        parameters=lambda: iter([SimpleNamespace(device="cuda:0", dtype="torch.bfloat16")]),
                    )

                    def fake_apply(audio_input, *, language, transcript_mode):
                        rows = [[100] for _ in range(total_chunks)]
                        return _Batch(
                            {
                                "input_features": _SliceTensor(rows),
                                "attention_mask": _SliceTensor(rows),
                                "decoder_input_ids": _SliceTensor([[1, 2]] * total_chunks),
                                "audio_chunk_index": [(0, i) for i in range(total_chunks)],
                            }
                        )

                    def fake_generate(**kwargs):
                        rows = kwargs["attention_mask"].shape[0]
                        recorded_batches.append(rows)
                        base = seq_counter["n"]
                        seq_counter["n"] += rows
                        seqs = [[1, 1, 1000 + base + i, 2] for i in range(rows)]
                        return SimpleNamespace(sequences=seqs, alignment_logits=seqs)

                    def fake_decode(seqs, **kw):
                        items = [f"C{s[2] - 1000}" for s in seqs]
                        if kw.get("audio_chunk_index") is not None:
                            return ["".join(items)]
                        return items

                    captured_asr_outs: list[dict] = []

                    def spy_transcribe(*args, **kwargs):
                        res = transcribe_cohere_transformers_cuda(*args, **kwargs)
                        captured_asr_outs.append(res)
                        return res

                    fake_model.generate = fake_generate
                    fake_processor = SimpleNamespace(
                        feature_extractor=SimpleNamespace(sampling_rate=16000, hop_length=160),
                        apply_transcription_request=fake_apply,
                        decode=fake_decode,
                        align_word_timestamps=lambda texts, logits, mask, *, language, **kw: [
                            {"chunks": [{"text": t, "timestamp": (0.1, 0.2)}]} for t in texts
                        ],
                    )
                    out = root / f"{label}.json"
                    out_pred = root / f"{label}.run1.json"
                    argv = [
                        "--config", str(REPO_ROOT / "configs/cuda_default.yaml"),
                        "--backend", "cohere-2b-cuda-senko",
                        "--audio", str(wav),
                        "--max-chunks-per-batch", str(batch_limit),
                        "--warmup-runs", "0",
                        "--measure-runs", "1",
                        "--save-predictions",
                        "--out", str(out),
                    ]
                    if guard_on:
                        argv.append("--cohere-guard")

                    monitor = type("_Monitor", (_NoTelemetry,), {"result": _NO_SAMPLES})
                    with (
                        patch.dict(sys.modules, {"torch": fake_torch}),
                        patch.object(sys, "argv", ["gpu_benchmark.py", *argv]),
                        patch("scripts.gpu_benchmark.load_cohere_transformers_cuda", return_value=(fake_processor, fake_model, 0.1)),
                        patch("scripts.gpu_benchmark.load_senko_diarizer", return_value=(SimpleNamespace(device="cuda"), "cuda", 0.1)),
                        patch("scripts.gpu_benchmark.transcribe_cohere_transformers_cuda", side_effect=spy_transcribe),
                        patch("scripts.gpu_benchmark.run_senko_diarization", return_value={"diarization_seconds": 0.05, "selected_turns": [{"start": 0.0, "end": 2.0, "speaker": "S0"}], "senko_version": "0.1.0"}),
                        patch("scripts.gpu_benchmark.GpuTelemetryMonitor", monitor),
                        patch("scripts.gpu_benchmark._read_cuda_peak_vram", return_value=(None, None)),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        gpu_benchmark_main()

                    self.assertEqual(recorded_batches, expected_batches)
                    summary = json.loads(out.read_text(encoding="utf-8"))
                    self.assertEqual(summary["provenance"]["effective_config"]["max_chunks_per_batch"], batch_limit)
                    self.assertEqual(summary["provenance"]["effective_config"]["cuda_dtype"], "bfloat16")
                    self.assertEqual(summary["provenance"]["observed_model_dtypes"], {"asr_parameter_dtypes": ["torch.bfloat16"]})
                    pred = json.loads(out_pred.read_text(encoding="utf-8"))
                    asr_out = captured_asr_outs[-1]
                    # Chunks stayed in exact order and word timestamp offsets stepped by 1.0s (100 frames * 10ms)
                    expected_text = "".join(f"C{i}" for i in range(total_chunks))
                    self.assertEqual(pred["text"], expected_text)
                    expected_word_count = 1 if (not guard_on and total_chunks <= batch_limit) else total_chunks
                    self.assertEqual(len(asr_out["words"]), expected_word_count)
                    self.assertAlmostEqual(asr_out["words"][0]["start"], 0.1, places=3)
                    if not guard_on and total_chunks > batch_limit:
                        self.assertAlmostEqual(asr_out["words"][-1]["start"], (total_chunks - 1) * 1.0 + 0.1, places=3)
                    else:
                        self.assertGreaterEqual(asr_out["words"][-1]["start"], asr_out["words"][0]["start"])


def _code_cell_sources() -> list[str]:
    nb = json.loads((REPO_ROOT / "deploy/cuda/colab_l4_benchmark.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


class TestRound2IntegrityChecks(unittest.TestCase):
    """End-to-end Round 2 regressions for R1-01, R1-02, and R1-03."""

    def test_r1_01_step5_and_group_status_verify_expected_and_recomputed_config(self):
        from scripts.gpu_benchmark import expected_config_for_argv
        from src.eval.provenance import compute_config_sha256

        # Normal real-CLI + fake-model summary must match expected_config_for_argv exactly
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            repo, results = _step5_sandbox(root)
            group = results / group_name("cohere-2b-cuda-senko", "smoke_45s")
            argv = _group_argv(
                "cohere-2b-cuda-senko",
                repo / "data/public/aishell4/audio/smoke_45s.wav",
                repo / "data/public/aishell4/gt/smoke_45s_gt.json",
                group / "summary.json",
            )
            _, expected_sha = expected_config_for_argv(argv)
            summary_data = json.loads((group / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_data["provenance"]["config_sha256"], expected_sha)
            self.assertEqual(
                compute_config_sha256(summary_data["provenance"]["effective_config"]),
                expected_sha,
            )

        mutations = {
            "batch_2_rehashed": lambda d: {
                **d,
                "provenance": {
                    **d["provenance"],
                    "effective_config": {**d["provenance"]["effective_config"], "max_chunks_per_batch": 2},
                    "config_sha256": compute_config_sha256(
                        {**d["provenance"]["effective_config"], "max_chunks_per_batch": 2}
                    ),
                },
            },
            "changed_config_only": lambda d: {
                **d,
                "provenance": {
                    **d["provenance"],
                    "effective_config": {**d["provenance"]["effective_config"], "max_chunks_per_batch": 2},
                },
            },
            "bad_sha": lambda d: {**d, "provenance": {**d["provenance"], "config_sha256": "a" * 64}},
            "missing_effective_config": lambda d: {
                **d,
                "provenance": {k: v for k, v in d["provenance"].items() if k != "effective_config"},
            },
        }
        for label, mutate in mutations.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                _, results = _step5_sandbox(root)
                group = results / group_name("cohere-2b-cuda-senko", "smoke_45s")
                _rewrite_json(group / "summary.json", mutate)
                before_bytes = (group / "summary.json").read_bytes()
                proc, downloads = _run_step5(root)
                self.assertNotEqual(proc.returncode, 0, msg=proc.stdout)
                self.assertIn(group.name, proc.stderr)
                self.assertEqual(list(results.rglob("score.json")), [])
                self.assertFalse((root / "content" / "p003b_results.tar.gz").exists())
                self.assertEqual(downloads, "")
                self.assertEqual((group / "summary.json").read_bytes(), before_bytes)

    def test_r1_02_step5_and_group_status_validate_speech_and_segments(self):
        bad_cases = {
            "nonempty_text_empty_lists": (
                lambda d: {**d, "turns": [], "segments": []},
                "has speech text but no scorable turns",
            ),
            "segments_null": (
                lambda d: {**d, "segments": [None]},
                "segments[0] is not an object",
            ),
            "missing_turns": (
                lambda d: {k: v for k, v in d.items() if k != "turns"},
                "missing list field 'turns'",
            ),
        }
        for label, (mutate, msg) in bad_cases.items():
            with self.subTest(bad=label), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                _, results = _step5_sandbox(root)
                group = results / group_name("cohere-2b-cuda-senko", "smoke_45s")
                _rewrite_json(group / "summary.run1.json", mutate)
                proc, downloads = _run_step5(root)
                self.assertNotEqual(proc.returncode, 0, msg=proc.stdout)
                self.assertIn(msg, proc.stderr)
                self.assertEqual(list(results.rglob("score.json")), [])
                self.assertFalse((root / "content" / "p003b_results.tar.gz").exists())
                self.assertEqual(downloads, "")

        ok_cases = {
            "silent_empty": lambda d: {**d, "text": "", "turns": [], "segments": []},
            "non_speech_tag_only": lambda d: {**d, "text": "[Laughter]", "turns": [], "segments": []},
            "non_speech_tag_with_turn": lambda d: {
                **d,
                "text": "[Laughter]",
                "turns": [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "[Laughter]"}],
                "segments": [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "[Laughter]"}],
            },
            "different_punctuation_allowed": lambda d: {**d, "text": "你 好，世 界！"},
        }
        for label, mutate in ok_cases.items():
            with self.subTest(ok=label), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                _, results = _step5_sandbox(root)
                group = results / group_name("cohere-2b-cuda-senko", "smoke_45s")
                _rewrite_json(group / "summary.run1.json", mutate)
                proc, downloads = _run_step5(root)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertTrue((root / "content" / "p003b_results.tar.gz").is_file())
                self.assertTrue(downloads.strip())

    def test_r1_03_step5_revalidates_manifest_and_slices_before_scoring(self):
        # Single-slice failures: tampered GT text, tampered WAV, missing GT, missing manifest
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            repo, results = _step5_sandbox(root)
            data = repo / "data" / "public" / "aishell4"
            gt = data / "gt" / "smoke_45s_gt.json"
            wav = data / "audio" / "smoke_45s.wav"
            manifest = data / "manifest.json"
            orig_gt = gt.read_bytes()
            orig_wav = wav.read_bytes()
            orig_manifest = manifest.read_bytes()

            for label, break_fn, msg in (
                (
                    "tampered_gt_text",
                    lambda: _rewrite_json(gt, lambda d: {**d, "turns": [{**d["turns"][0], "text": "被竄改"}, *d["turns"][1:]]}),
                    "smoke_45s: gt SHA-256 mismatch",
                ),
                (
                    "tampered_wav",
                    lambda: wav.write_bytes(orig_wav[:-2] + b"\x01\x02"),
                    "provenance.audio_sha256=",
                ),
                ("missing_gt", lambda: gt.unlink(), "smoke_45s: gt file missing"),
                ("missing_manifest", lambda: manifest.unlink(), "Missing published manifest"),
            ):
                with self.subTest(case=label):
                    gt.write_bytes(orig_gt)
                    wav.write_bytes(orig_wav)
                    manifest.write_bytes(orig_manifest)
                    break_fn()
                    proc, downloads = _run_step5(root)
                    self.assertNotEqual(proc.returncode, 0, msg=proc.stdout)
                    self.assertIn(msg, proc.stderr)
                    self.assertEqual(list(results.rglob("score.json")), [])
                    self.assertFalse((root / "content" / "p003b_results.tar.gz").exists())
                    self.assertEqual(downloads, "")

            # Restore -> passes
            gt.write_bytes(orig_gt)
            wav.write_bytes(orig_wav)
            manifest.write_bytes(orig_manifest)
            proc, downloads = _run_step5(root)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((root / "content" / "p003b_results.tar.gz").is_file())

        # Later finished slice tampered while earlier slice is intact -> earlier slice MUST NOT be scored;
        # after restore, un-run later slice (overlap_3m) must NOT block scoring completed slices.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            repo, results = _step5_sandbox(root, slices=("smoke_45s", "short_4m"))
            short_gt = repo / "data" / "public" / "aishell4" / "gt" / "short_4m_gt.json"
            orig_short_gt = short_gt.read_bytes()
            _rewrite_json(
                short_gt,
                lambda d: {**d, "turns": [{**d["turns"][0], "text": "後半被竄改"}, *d["turns"][1:]]},
            )
            proc, downloads = _run_step5(root)
            self.assertNotEqual(proc.returncode, 0, msg=proc.stdout)
            self.assertIn("short_4m: gt SHA-256 mismatch", proc.stderr)
            self.assertEqual(list(results.rglob("score.json")), [])
            self.assertFalse((root / "content" / "p003b_results.tar.gz").exists())
            self.assertEqual(downloads, "")

            short_gt.write_bytes(orig_short_gt)
            proc, downloads = _run_step5(root)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(len(list(results.rglob("score.json"))), 4)
            self.assertTrue((root / "content" / "p003b_results.tar.gz").is_file())


def _write_tone_wav(path: Path, *, seconds: float = 1.0, amplitude: int = 8000) -> None:
    import struct
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<h", amplitude) * int(seconds * 16000))


class _LoopbackHttpServer:
    """Context manager running an isolated 127.0.0.1 HTTP server on an ephemeral port."""

    def __init__(self, handler_cls) -> None:
        from http.server import ThreadingHTTPServer
        import threading

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_LoopbackHttpServer":
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2.0)


class TestP006AOfflinePreflight(unittest.TestCase):
    """P-006A isolated offline tests for A-01, A-03, A-04, and A-05 (no real Docker/GPU/HTTP)."""

    def test_a01_start_vllm_cohere_stub_covers_ready_wrong_model_health_exit_and_timeout(self):
        from http.server import BaseHTTPRequestHandler

        state = {"health": 200, "models": {"data": [{"id": "cohere"}]}}

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    self.send_response(state["health"])
                    self.end_headers()
                    return
                if self.path == "/v1/models":
                    body = json.dumps(state["models"]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, format, *args):
                return

        def run_stub(running: str, port: int, *, wait_sec: int = 2) -> subprocess.CompletedProcess:
            with tempfile.TemporaryDirectory() as tmpdir:
                td = Path(tmpdir)
                bin_dir = td / "bin"
                bin_dir.mkdir()
                fake_docker = bin_dir / "docker"
                fake_docker.write_text(
                    "#!/usr/bin/env bash\n"
                    'case "$1" in\n'
                    '  info) exit 0 ;;\n'
                    '  image) exit 0 ;;\n'
                    '  ps) echo "" ;;\n'
                    '  run) echo "fake-cid" ;;\n'
                    f'  inspect) echo "{running}" ;;\n'
                    '  logs) echo "fake-logs" ;;\n'
                    '  rm) exit 0 ;;\n'
                    "esac\n",
                    encoding="utf-8",
                )
                fake_docker.chmod(0o755)
                env = {
                    "PATH": f"{bin_dir}:/usr/bin:/bin:/usr/local/bin",
                    "PYTHON_BIN": sys.executable,
                    "REQUIRE_CUDA": "0",
                    "HF_HOME": str(td / "hf"),
                    "VLLM_ENV_CHECK_OUT": str(td / "env.json"),
                    "VLLM_PORT": str(port),
                    "VLLM_PROBE_HOST": "127.0.0.1",
                    "VLLM_SERVED_NAME": "cohere",
                    "VLLM_WAIT_TIMEOUT_SEC": str(wait_sec),
                    "VLLM_WAIT_POLL_INTERVAL_SEC": "0.1",
                }
                return subprocess.run(
                    ["bash", "deploy/cuda/start_vllm_cohere.sh"],
                    cwd=str(REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )

        with _LoopbackHttpServer(_Handler) as srv:
            # Ready
            state["health"] = 200
            state["models"] = {"data": [{"id": "cohere"}]}
            ok = run_stub("true", srv.port, wait_sec=2)
            self.assertEqual(ok.returncode, 0, msg=ok.stderr + ok.stdout)
            self.assertIn("is READY", ok.stdout)

            # Wrong served model -> timeout
            state["models"] = {"data": [{"id": "wrong-model"}]}
            bad_model = run_stub("true", srv.port, wait_sec=1)
            self.assertNotEqual(bad_model.returncode, 0)
            self.assertIn("failed health check", bad_model.stderr)

            # Health failure -> timeout
            state["health"] = 503
            state["models"] = {"data": [{"id": "cohere"}]}
            bad_health = run_stub("true", srv.port, wait_sec=1)
            self.assertNotEqual(bad_health.returncode, 0)
            self.assertIn("failed health check", bad_health.stderr)

            # Container stops unexpectedly
            exited = run_stub("false", srv.port, wait_sec=2)
            self.assertNotEqual(exited.returncode, 0)
            self.assertIn("stopped unexpectedly", exited.stderr)

    def test_a01_vllm_http_contract_and_verbose_words_validation(self):
        import time
        from http.server import BaseHTTPRequestHandler
        import requests
        from src.asr.cohere_vllm import parse_openai_verbose_words, transcribe_cohere_vllm_http

        mode = {"kind": "ok"}

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                kind = mode["kind"]
                if kind == "sleep":
                    time.sleep(0.35)
                if kind == "http500":
                    self.send_response(500)
                    self.end_headers()
                    return
                if kind == "bad_json":
                    body = b"{not-json"
                elif kind == "list_json":
                    body = b'["unexpected"]'
                else:
                    body = json.dumps(
                        {
                            "text": "你好",
                            "words": [
                                {"word": "你", "start": 0.1, "end": 0.3},
                                {"word": "好", "start": 0.3, "end": 0.6},
                            ],
                        }
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except BrokenPipeError:
                    pass

            def log_message(self, format, *args):
                return

        with tempfile.TemporaryDirectory() as tmpdir, _LoopbackHttpServer(_Handler) as srv:
            wav = Path(tmpdir) / "s.wav"
            _write_tone_wav(wav, seconds=1.0)

            res = transcribe_cohere_vllm_http(wav, base_url=srv.base_url, model="cohere", timeout=2.0)
            self.assertEqual(res["text"], "你好")
            self.assertEqual(len(res["words"]), 2)

            mode["kind"] = "sleep"
            with self.assertRaises(requests.exceptions.ReadTimeout):
                transcribe_cohere_vllm_http(wav, base_url=srv.base_url, timeout=0.05)

            mode["kind"] = "http500"
            with self.assertRaises(requests.exceptions.HTTPError):
                transcribe_cohere_vllm_http(wav, base_url=srv.base_url, timeout=2.0)

            mode["kind"] = "bad_json"
            with self.assertRaises(ValueError):
                transcribe_cohere_vllm_http(wav, base_url=srv.base_url, timeout=2.0)

            mode["kind"] = "list_json"
            with self.assertRaisesRegex(ValueError, "Expected JSON object"):
                transcribe_cohere_vllm_http(wav, base_url=srv.base_url, timeout=2.0)

        for bad_payload in (
            {"words": [None]},
            {"words": "not-a-list"},
            {"words": [{"word": "a", "start": 0.1, "end": float("nan")}]},
            {"words": [{"word": "a", "start": float("inf"), "end": 0.5}]},
            {"words": [{"word": "a", "start": True, "end": 0.5}]},
        ):
            with self.subTest(payload=bad_payload), self.assertRaises(ValueError):
                parse_openai_verbose_words(bad_payload)

    def test_a03_concurrency_overlap_serialization_failures_and_empty_outputs(self):
        import threading
        import time

        # 1) True ASR overlap in asr-only mode (Senko never called) + serialized Senko in end-to-end
        lock = threading.Lock()
        asr_active = {"now": 0, "max": 0}
        senko_active = {"now": 0, "max": 0, "calls": 0}
        both_in_asr = threading.Barrier(2, timeout=2.0)

        def overlapping_vllm(audio, **kwargs):
            with lock:
                asr_active["now"] += 1
                asr_active["max"] = max(asr_active["max"], asr_active["now"])
            try:
                try:
                    both_in_asr.wait()
                except threading.BrokenBarrierError:
                    pass
                time.sleep(0.02)
            finally:
                with lock:
                    asr_active["now"] -= 1
            return {
                "text": "測試",
                "words": [{"text": "測", "start": 0.1, "end": 0.3}, {"text": "試", "start": 0.3, "end": 0.5}],
                "asr_seconds": 0.02,
            }

        def tracked_senko(diar, audio, **kwargs):
            with lock:
                senko_active["calls"] += 1
                senko_active["now"] += 1
                senko_active["max"] = max(senko_active["max"], senko_active["now"])
            try:
                time.sleep(0.02)
            finally:
                with lock:
                    senko_active["now"] -= 1
            return {
                "diarization_seconds": 0.02,
                "selected_turns": [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}],
                "senko_version": "0.1.0",
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            tone = Path(tmpdir) / "tone.wav"
            silent = Path(tmpdir) / "silent.wav"
            _write_tone_wav(tone, seconds=1.0, amplitude=8000)
            _write_silent_wav(silent, seconds=1.0)

            with (
                patch("scripts.gpu_benchmark.transcribe_cohere_vllm_http", side_effect=overlapping_vllm),
                patch("scripts.gpu_benchmark.run_senko_diarization", side_effect=tracked_senko),
            ):
                asr_res = run_concurrency_sweep(
                    tone, 1.0, [2], modes=["asr-only"], requests_per_level=2, diarizer="DIAR", gpu_query_fn=lambda: None
                )
            self.assertGreaterEqual(asr_active["max"], 2)
            self.assertEqual(senko_active["calls"], 0)
            self.assertEqual(asr_res["asr-only"][0]["success_rate"], 1.0)

            both_in_asr.reset()
            with (
                patch("scripts.gpu_benchmark.transcribe_cohere_vllm_http", side_effect=overlapping_vllm),
                patch("scripts.gpu_benchmark.run_senko_diarization", side_effect=tracked_senko),
            ):
                e2e_res = run_concurrency_sweep(
                    tone, 1.0, [2], modes=["end-to-end"], requests_per_level=4, diarizer="DIAR", gpu_query_fn=lambda: None
                )
            self.assertEqual(senko_active["max"], 1)
            self.assertEqual(senko_active["calls"], 4)
            self.assertEqual(e2e_res["end-to-end"][0]["succeeded"] + e2e_res["end-to-end"][0]["failed"], 4)

            # 2) Non-silent empty ASR & speech without words fail; silent empty ASR passes
            with patch(
                "scripts.gpu_benchmark.transcribe_cohere_vllm_http",
                return_value={"text": "", "words": [], "asr_seconds": 0.01},
            ):
                empty_fail = run_concurrency_sweep(
                    tone, 1.0, [2], modes=["asr-only"], requests_per_level=2, gpu_hourly_cost=45.0, gpu_query_fn=lambda: None
                )["asr-only"][0]
            self.assertEqual((empty_fail["succeeded"], empty_fail["failed"]), (0, 2))
            self.assertEqual(empty_fail["audio_hours_per_wall_hour"], 0.0)
            self.assertIsNone(empty_fail["cost_per_audio_hour"])

            with patch(
                "scripts.gpu_benchmark.transcribe_cohere_vllm_http",
                return_value={"text": "你好", "words": [], "asr_seconds": 0.01},
            ):
                no_words_fail = run_concurrency_sweep(
                    tone, 1.0, [2], modes=["asr-only"], requests_per_level=2, gpu_query_fn=lambda: None
                )["asr-only"][0]
            self.assertEqual((no_words_fail["succeeded"], no_words_fail["failed"]), (0, 2))

            with patch(
                "scripts.gpu_benchmark.transcribe_cohere_vllm_http",
                return_value={"text": "", "words": [], "asr_seconds": 0.01},
            ):
                silent_ok = run_concurrency_sweep(
                    silent, 1.0, [2], modes=["asr-only"], requests_per_level=2, gpu_query_fn=lambda: None
                )["asr-only"][0]
            self.assertEqual((silent_ok["succeeded"], silent_ok["failed"]), (2, 0))

            # 3) Partial failure: succeeded + failed == total
            calls = {"n": 0}

            def flaky_vllm(audio, **kwargs):
                with lock:
                    calls["n"] += 1
                    idx = calls["n"]
                if idx == 2:
                    raise TimeoutError("simulated timeout")
                return {
                    "text": "測試",
                    "words": [{"text": "測", "start": 0.1, "end": 0.3}, {"text": "試", "start": 0.3, "end": 0.5}],
                    "asr_seconds": 0.01,
                }

            with patch("scripts.gpu_benchmark.transcribe_cohere_vllm_http", side_effect=flaky_vllm):
                partial = run_concurrency_sweep(
                    tone, 1.0, [2], modes=["asr-only"], requests_per_level=4, gpu_hourly_cost=45.0, gpu_query_fn=lambda: None
                )["asr-only"][0]
            self.assertEqual((partial["succeeded"], partial["failed"], partial["total_requests"]), (3, 1, 4))
            self.assertEqual(partial["success_rate"], 0.75)

    def test_a04_segmented_cli_drill_resume_skip_and_reject(self):
        from scripts.gpu_benchmark import expected_config_for_argv, group_status
        from scripts.prepare_aishell4 import sha256_file

        def fake_vllm(audio, **kwargs):
            return {
                "text": "你好",
                "words": [{"text": "你", "start": 0.1, "end": 0.3}, {"text": "好", "start": 0.3, "end": 0.5}],
                "asr_seconds": 0.01,
                "alignment_fallbacks": [],
                "asr_non_punct_chars": 2,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            wav = root / "smoke_45s.wav"
            _write_tone_wav(wav, seconds=1.0)
            audio_sha = sha256_file(wav)

            run_plan = [("asr-only", 1), ("asr-only", 2), ("end-to-end", 1), ("end-to-end", 2)]
            saved_hashes: dict[tuple[str, int], str] = {}

            for mode, level in run_plan:
                gdir = root / f"conc_{mode}_c{level}"
                out = gdir / "summary.json"
                argv = [
                    "--config", str(REPO_ROOT / "configs/cuda_default.yaml"),
                    "--backend", "cohere-2b-vllm-senko",
                    "--audio", str(wav),
                    "--warmup-runs", "0",
                    "--measure-runs", "1",
                    "--concurrency", str(level),
                    "--concurrency-mode", mode,
                    "--requests-per-level", "2",
                    "--out", str(out),
                ]
                _, exp_cfg_sha = expected_config_for_argv(argv)
                self.assertEqual(
                    group_status(
                        gdir,
                        backend="cohere-2b-vllm-senko",
                        audio=wav.name,
                        expected_audio_sha256=audio_sha,
                        expected_config_sha256=exp_cfg_sha,
                        expected_runs=(1,),
                        require_predictions=False,
                        expected_concurrency_modes=(mode,),
                        expected_concurrency_levels=(level,),
                    ),
                    ("absent", []),
                )
                with (
                    patch("scripts.gpu_benchmark.transcribe_cohere_vllm_http", side_effect=fake_vllm),
                    patch("scripts.gpu_benchmark.load_senko_diarizer", return_value=(SimpleNamespace(device="cuda"), "cuda", 0.05)),
                    patch("scripts.gpu_benchmark.run_senko_diarization", return_value={"diarization_seconds": 0.01, "selected_turns": [{"start": 0.0, "end": 1.0, "speaker": "S0"}], "senko_version": "0.1.0"}),
                    patch("scripts.gpu_benchmark.GpuTelemetryMonitor", _NoTelemetry),
                    patch("scripts.gpu_benchmark._read_cuda_peak_vram", return_value=(None, None)),
                    patch.object(sys, "argv", ["gpu_benchmark.py", *argv]),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    gpu_benchmark_main()

                saved_hashes[(mode, level)] = sha256_file(out)
                self.assertEqual(
                    group_status(
                        gdir,
                        backend="cohere-2b-vllm-senko",
                        audio=wav.name,
                        expected_audio_sha256=audio_sha,
                        expected_config_sha256=exp_cfg_sha,
                        expected_runs=(1,),
                        require_predictions=False,
                        expected_concurrency_modes=(mode,),
                        expected_concurrency_levels=(level,),
                    ),
                    ("complete", []),
                )
                # Config mismatch (wrong level) must be rejected
                st, _ = group_status(
                    gdir,
                    backend="cohere-2b-vllm-senko",
                    audio=wav.name,
                    expected_audio_sha256=audio_sha,
                    expected_config_sha256=exp_cfg_sha,
                    expected_runs=(1,),
                    require_predictions=False,
                    expected_concurrency_modes=(mode,),
                    expected_concurrency_levels=(99,),
                )
                self.assertEqual(st, "broken")

            # Confirm earlier summaries stayed byte-identical
            for (mode, level), digest in saved_hashes.items():
                self.assertEqual(sha256_file(root / f"conc_{mode}_c{level}" / "summary.json"), digest)

    def test_a05_cost_arithmetic_and_zero_success_or_missing_price(self):
        # 45s audio, 3 of 4 succeeded, 30s wall clock -> 4.5 audio hr / wall hr; at 45 TWD/hr -> 10 TWD/audio-hr
        res = compute_throughput_and_cost(
            total_audio_seconds=45.0 * 3,
            wall_clock_seconds=30.0,
            gpu_hourly_cost=45.0,
        )
        self.assertEqual(res["audio_hours_per_wall_hour"], 4.5)
        self.assertEqual(res["cost_per_audio_hour"], 10.0)

        no_ok = compute_throughput_and_cost(
            total_audio_seconds=0.0,
            wall_clock_seconds=30.0,
            gpu_hourly_cost=45.0,
        )
        self.assertEqual(no_ok["audio_hours_per_wall_hour"], 0.0)
        self.assertIsNone(no_ok["cost_per_audio_hour"])

        no_price = compute_throughput_and_cost(
            total_audio_seconds=45.0 * 3,
            wall_clock_seconds=30.0,
            gpu_hourly_cost=None,
        )
        self.assertEqual(no_price["audio_hours_per_wall_hour"], 4.5)
        self.assertIsNone(no_price["cost_per_audio_hour"])

    def _extract_runbook_helpers(self) -> str:
        readme = (Path(__file__).resolve().parent.parent / "deploy" / "cuda" / "README.md").read_text(encoding="utf-8")
        marker = "run_guarded_group() {"
        self.assertIn(marker, readme)
        start = readme.index(marker)
        end = readme.index("\n```", start)
        return readme[start:end]

    def test_r1_01_doc_runbook_helpers_guard_skip_and_refuse_overwrite(self):
        helpers = self._extract_runbook_helpers()
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            sim = Path(tmpdir) / "sim"
            audio_dir = sim / "data" / "public" / "aishell4" / "audio"
            gt_dir = sim / "data" / "public" / "aishell4" / "gt"
            audio_dir.mkdir(parents=True)
            gt_dir.mkdir(parents=True)
            wav = audio_dir / "smoke_45s.wav"
            gt = gt_dir / "smoke_45s_gt.json"
            _write_tone_wav(wav, seconds=1.0)
            _write_synthetic_gt(gt, seconds=1.0)
            (sim / "configs").symlink_to(repo_root / "configs", target_is_directory=True)

            out_dir = sim / "out"
            out_dir.mkdir()
            calls_log = sim / "calls.log"
            stub_bin = sim / "bin"
            stub_bin.mkdir()
            stub_py = stub_bin / "python"
            stub_py.write_text(
                f"""#!{sys.executable}
import contextlib, io, runpy, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path({str(repo_root)!r})
CALLS = Path({str(calls_log)!r})
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

args = sys.argv[1:]
if args and args[0] == "-":
    code = sys.stdin.read()
    sys.argv = args
    exec(compile(code, "<runbook_helper>", "exec"), {{"__name__": "__main__"}})
elif args and args[0] == "scripts/gpu_benchmark.py":
    with CALLS.open("a", encoding="utf-8") as fh:
        fh.write("gpu_benchmark " + " ".join(args[1:]) + "\\n")
    import scripts.gpu_benchmark as g
    import test_gpu_benchmark as t
    backend = args[args.index("--backend") + 1]
    if backend in ("cohere-2b-cuda-senko", "cohere-nano-cuda-senko"):
        t._run_cli(args[1:], t._FakeCudaStack(), vram=(None, None), telemetry=t._NO_SAMPLES)
    else:
        with (
            patch.object(g, "transcribe_cohere_vllm_http", return_value=dict(text="hi", words=[dict(text="hi", start=0.1, end=0.4)], asr_non_punct_chars=2, alignment_fallbacks=[], asr_seconds=0.01)),
            patch.object(g, "load_senko_diarizer", return_value=(SimpleNamespace(device="cuda"), "cuda", 0.05)),
            patch.object(g, "run_senko_diarization", return_value=dict(diarization_seconds=0.01, selected_turns=[dict(start=0.0, end=1.0, speaker="S0")], senko_version="0.1.0")),
            patch.object(g, "GpuTelemetryMonitor", t._NoTelemetry),
            patch.object(g, "_read_cuda_peak_vram", return_value=(None, None)),
            patch.object(sys, "argv", ["gpu_benchmark.py", *args[1:]]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            g.main()
elif args and args[0] == "scripts/score.py":
    with CALLS.open("a", encoding="utf-8") as fh:
        fh.write("score " + " ".join(args[1:]) + "\\n")
    sys.argv = [str(REPO / "scripts" / "score.py"), *args[1:]]
    runpy.run_path(str(REPO / "scripts" / "score.py"), run_name="__main__")
else:
    raise SystemExit(f"unexpected stub args: {{args!r}}")
""",
                encoding="utf-8",
            )
            stub_py.chmod(0o755)
            base_env = {**os.environ, "PATH": f"{stub_bin}:{os.environ['PATH']}"}
            env = {**base_env, "OUT": str(out_dir)}

            def run_bash(snippet: str, *, use_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    ["bash", "-c", f"set -eu\n{helpers}\n{snippet}"],
                    cwd=str(sim),
                    env=use_env or env,
                    capture_output=True,
                    text=True,
                )

            def read_new_calls(start_idx: int) -> tuple[int, int]:
                lines = calls_log.read_text(encoding="utf-8").splitlines()[start_idx:] if calls_log.exists() else []
                bench = sum(1 for line in lines if line.startswith("gpu_benchmark "))
                score = sum(1 for line in lines if line.startswith("score "))
                return bench, score

            def snapshot_dir(d: Path) -> dict[str, tuple[bytes, int]]:
                return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(d.iterdir()) if p.is_file()}

            def assert_valid_score(score_path: Path, expected_pred_name: str) -> None:
                data = json.loads(score_path.read_text(encoding="utf-8"))
                self.assertEqual(data["gt"], gt.name)
                rows = data["results"]
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["file"], expected_pred_name)
                for key in ("cer", "cpcer", "der_collar", "der_strict"):
                    self.assertIsInstance(rows[0][key], dict)

            def assert_no_double_score(d: Path) -> None:
                self.assertEqual([p.name for p in d.glob("*.score.score.json")], [])

            # 0) Unset or empty OUT must stop cleanly without creating any directory/file.
            for label, bad_env in (
                ("unset_out", {k: v for k, v in base_env.items() if k != "OUT"}),
                ("empty_out", {**base_env, "OUT": ""}),
            ):
                with self.subTest(case=label):
                    for cmd in (
                        "run_p006b_group cohere-2b-cuda-senko smoke_45s off 16 1 3",
                        "run_p006c_single cohere-2b-vllm-senko smoke_45s",
                        "run_p006c_level probe smoke_45s asr-only 1 2 12.0",
                    ):
                        res = run_bash(cmd, use_env=bad_env)
                        self.assertNotEqual(res.returncode, 0)
                        self.assertIn("OUT", res.stderr)
            self.assertEqual(list(out_dir.iterdir()), [])
            self.assertFalse(calls_log.exists())

            # A valid fingerprint must block a later content change before spawning the CLI.
            from src.eval.provenance import compute_bundle_content_sha256
            readme = sim / "README.md"
            readme.write_text("initial")
            digest, count = compute_bundle_content_sha256(sim)
            self.assertTrue(digest)
            meta = sim / ".bundle_version.json"
            meta.write_text(json.dumps(dict(bundle_content_sha256=digest, bundle_file_count=count)))
            readme.write_text("changed")
            blocked = run_bash("run_p006c_level probe smoke_45s asr-only 1 2 12.0")
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("bundle_integrity mismatch", blocked.stderr)
            self.assertFalse(calls_log.exists())
            meta.unlink()
            readme.unlink()

            # 1) Full B (3 runs) and C single (1 run) lifecycle with REAL scripts/score.py
            for label, cmd, gdir, n_runs in (
                (
                    "p006b_3runs",
                    "run_p006b_group cohere-2b-cuda-senko smoke_45s off 16 1 3",
                    out_dir / "p006b_2b-cuda-senko_smoke_45s_goff_b16",
                    3,
                ),
                (
                    "p006c_single_1run",
                    "run_p006c_single cohere-2b-vllm-senko smoke_45s",
                    out_dir / "single_cohere-2b-vllm-senko_smoke_45s",
                    1,
                ),
            ):
                with self.subTest(flow=label):
                    # First run: bench=1, scorer=n_runs
                    c0 = len(calls_log.read_text(encoding="utf-8").splitlines()) if calls_log.exists() else 0
                    r1 = run_bash(cmd)
                    self.assertEqual(r1.returncode, 0, msg=r1.stderr)
                    self.assertEqual(read_new_calls(c0), (1, n_runs))
                    for n in range(1, n_runs + 1):
                        assert_valid_score(gdir / f"summary.run{n}.score.json", f"summary.run{n}.json")
                    assert_no_double_score(gdir)
                    snap_first = snapshot_dir(gdir)

                    # Full replay: bench=0, scorer=0, file list + SHA-256 + mtime unchanged
                    c1 = len(calls_log.read_text(encoding="utf-8").splitlines())
                    r2 = run_bash(cmd)
                    self.assertEqual(r2.returncode, 0, msg=r2.stderr)
                    self.assertIn("SKIP complete", r2.stdout)
                    self.assertIn("SKIP score complete", r2.stdout)
                    self.assertEqual(read_new_calls(c1), (0, 0))
                    self.assertEqual(snapshot_dir(gdir), snap_first)
                    assert_no_double_score(gdir)

                    # Missing 1 score file: bench=0, scorer=1, only missing file recreated
                    target_n = 2 if n_runs == 3 else 1
                    target_score = gdir / f"summary.run{target_n}.score.json"
                    target_score.unlink()
                    snap_before_rescore = snapshot_dir(gdir)
                    c2 = len(calls_log.read_text(encoding="utf-8").splitlines())
                    r3 = run_bash(cmd)
                    self.assertEqual(r3.returncode, 0, msg=r3.stderr)
                    self.assertEqual(read_new_calls(c2), (0, 1))
                    assert_valid_score(target_score, f"summary.run{target_n}.json")
                    assert_no_double_score(gdir)
                    snap_after_rescore = snapshot_dir(gdir)
                    for fname, meta in snap_before_rescore.items():
                        self.assertEqual(snap_after_rescore[fname], meta)

                    # Independent error case A: corrupt score -> bench=0, scorer=0, non-zero exit, preserved
                    orig_score_bytes = target_score.read_bytes()
                    target_score.write_text("{not valid json", encoding="utf-8")
                    snap_corrupt = snapshot_dir(gdir)
                    c3 = len(calls_log.read_text(encoding="utf-8").splitlines())
                    r_bad_json = run_bash(cmd)
                    self.assertNotEqual(r_bad_json.returncode, 0)
                    self.assertEqual(read_new_calls(c3), (0, 0))
                    self.assertEqual(snapshot_dir(gdir), snap_corrupt)
                    assert_no_double_score(gdir)

                    # Independent error case B: mismatched score (wrong gt) -> bench=0, scorer=0, preserved
                    parsed = json.loads(orig_score_bytes.decode("utf-8"))
                    parsed["gt"] = "other_gt.json"
                    target_score.write_text(json.dumps(parsed), encoding="utf-8")
                    snap_mismatch = snapshot_dir(gdir)
                    c4 = len(calls_log.read_text(encoding="utf-8").splitlines())
                    r_mismatch = run_bash(cmd)
                    self.assertNotEqual(r_mismatch.returncode, 0)
                    self.assertEqual(read_new_calls(c4), (0, 0))
                    self.assertEqual(snapshot_dir(gdir), snap_mismatch)
                    assert_no_double_score(gdir)

                    # Restore valid score, then independent error case C: missing prediction -> bench=0, scorer=0
                    target_score.write_bytes(orig_score_bytes)
                    pred_path = gdir / f"summary.run{target_n}.json"
                    pred_bytes = pred_path.read_bytes()
                    pred_path.unlink()
                    snap_no_pred = snapshot_dir(gdir)
                    c5 = len(calls_log.read_text(encoding="utf-8").splitlines())
                    r_no_pred = run_bash(cmd)
                    self.assertNotEqual(r_no_pred.returncode, 0)
                    self.assertEqual(read_new_calls(c5), (0, 0))
                    self.assertEqual(snapshot_dir(gdir), snap_no_pred)
                    assert_no_double_score(gdir)
                    pred_path.write_bytes(pred_bytes)

            # Both backends use the same GT and prediction filenames.
            cuda_score = out_dir / "p006b_2b-cuda-senko_smoke_45s_goff_b16" / "summary.run1.score.json"
            single_dir = out_dir / "single_cohere-2b-vllm-senko_smoke_45s"
            score = single_dir / "summary.run1.score.json"
            original = score.read_bytes()
            empty = json.loads(original)
            empty["results"][0].update(cer={}, cpcer={}, der_collar={}, der_strict={})
            for case, invalid in (
                ("wrong_backend", cuda_score.read_bytes()),
                ("empty_metrics", json.dumps(empty).encode()),
            ):
                with self.subTest(case=case):
                    score.write_bytes(invalid)
                    before = snapshot_dir(single_dir)
                    start = len(calls_log.read_text(encoding="utf-8").splitlines())
                    result = run_bash("run_p006c_single cohere-2b-vllm-senko smoke_45s")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("STOP broken score", result.stderr)
                    self.assertEqual(read_new_calls(start), (0, 0))
                    self.assertEqual(snapshot_dir(single_dir), before)
            score.write_bytes(original)

            # 2) Concurrency level guard regressions (probe vs full, replay skip, 2 -> 4 refuse overwrite)
            c_idx = len(calls_log.read_text(encoding="utf-8").splitlines())
            rc1 = run_bash("run_p006c_level probe smoke_45s end-to-end 1 2 12.0")
            self.assertEqual(rc1.returncode, 0, msg=rc1.stderr)
            self.assertEqual(read_new_calls(c_idx), (1, 0))
            conc_sum = out_dir / "conc_probe_smoke_45s_end-to-end_c1" / "summary.json"
            conc_bytes = conc_sum.read_bytes()

            c_idx2 = len(calls_log.read_text(encoding="utf-8").splitlines())
            rc2 = run_bash("run_p006c_level probe smoke_45s end-to-end 1 2 12.0")
            self.assertEqual(rc2.returncode, 0, msg=rc2.stderr)
            self.assertIn("SKIP complete", rc2.stdout)
            self.assertEqual(read_new_calls(c_idx2), (0, 0))
            self.assertEqual(conc_sum.read_bytes(), conc_bytes)

            c_idx3 = len(calls_log.read_text(encoding="utf-8").splitlines())
            rc3 = run_bash("run_p006c_level probe smoke_45s end-to-end 1 4 12.0")
            self.assertNotEqual(rc3.returncode, 0)
            self.assertIn("STOP broken", rc3.stderr)
            self.assertEqual(read_new_calls(c_idx3), (0, 0))
            self.assertEqual(conc_sum.read_bytes(), conc_bytes)

            c_idx4 = len(calls_log.read_text(encoding="utf-8").splitlines())
            rc4 = run_bash("run_p006c_level full smoke_45s asr-only 1 2 12.0")
            self.assertEqual(rc4.returncode, 0, msg=rc4.stderr)
            self.assertEqual(read_new_calls(c_idx4), (1, 0))

    def test_r1_02_concurrency_summary_rejects_minimal_duplicate_wrong_count_and_all_failed(self):
        from scripts.gpu_benchmark import expected_config_for_argv, group_status
        from src.eval.provenance import compute_config_sha256
        import contextlib
        import hashlib
        import io
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            wav = root / "smoke.wav"
            _write_tone_wav(wav, seconds=1.0)
            audio_sha = hashlib.sha256(wav.read_bytes()).hexdigest()
            gdir = root / "conc_e2e_c1"
            gdir.mkdir()
            sf = gdir / "summary.json"
            argv = [
                "--backend", "cohere-2b-vllm-senko",
                "--audio", str(wav),
                "--no-allow-online",
                "--senko-device", "cuda",
                "--warmup-runs", "0",
                "--measure-runs", "1",
                "--concurrency", "1",
                "--concurrency-mode", "end-to-end",
                "--requests-per-level", "4",
                "--gpu-hourly-cost", "12.0",
                "--out", str(sf),
            ]
            _, cfg_sha = expected_config_for_argv(argv)
            with (
                patch("scripts.gpu_benchmark.transcribe_cohere_vllm_http", return_value=dict(text="hi", words=[dict(text="hi", start=0.1, end=0.4)], asr_non_punct_chars=2, alignment_fallbacks=[], asr_seconds=0.01)),
                patch("scripts.gpu_benchmark.load_senko_diarizer", return_value=(SimpleNamespace(device="cuda"), "cuda", 0.05)),
                patch("scripts.gpu_benchmark.run_senko_diarization", return_value=dict(diarization_seconds=0.01, selected_turns=[dict(start=0.0, end=1.0, speaker="S0")], senko_version="0.1.0")),
                patch("scripts.gpu_benchmark.GpuTelemetryMonitor", _NoTelemetry),
                patch("scripts.gpu_benchmark._read_cuda_peak_vram", return_value=(None, None)),
                patch.object(sys, "argv", ["gpu_benchmark.py", *argv]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                gpu_benchmark_main()

            def check(expected_sha: str = cfg_sha):
                return group_status(
                    gdir,
                    backend="cohere-2b-vllm-senko",
                    audio=wav.name,
                    expected_audio_sha256=audio_sha,
                    expected_config_sha256=expected_sha,
                    expected_runs=(1,),
                    require_predictions=False,
                    expected_concurrency_modes=("end-to-end",),
                    expected_concurrency_levels=(1,),
                )

            self.assertEqual(check(), ("complete", []))
            base = json.loads(sf.read_text(encoding="utf-8"))

            mutations = {
                "minimal": lambda d: d["concurrency_sweep"]["end-to-end"].__setitem__(
                    0, {"concurrency": 1, "total_requests": 4, "succeeded": 4, "failed": 0}
                ),
                "duplicate": lambda d: d["concurrency_sweep"]["end-to-end"].append(
                    dict(d["concurrency_sweep"]["end-to-end"][0])
                ),
                "wrong_explicit_request_count": lambda d: d["concurrency_sweep"]["end-to-end"][0].update(
                    total_requests=1, succeeded=1, failed=0
                ),
                "all_failed": lambda d: d["concurrency_sweep"]["end-to-end"][0].update(
                    succeeded=0, failed=4, success_rate=0.0, audio_hours_per_wall_hour=0.0, cost_per_audio_hour=None
                ),
            }
            for label, mutate in mutations.items():
                with self.subTest(case=label):
                    data = json.loads(json.dumps(base))
                    mutate(data)
                    sf.write_text(json.dumps(data), encoding="utf-8")
                    status, problems = check()
                    self.assertEqual(status, "broken", msg=f"{label}: {problems}")

            # Default requests_per_level=0 requires max(32, 4 * 1) == 32 requests.
            def_data = json.loads(json.dumps(base))
            def_data["provenance"]["effective_config"]["requests_per_level"] = 0
            def_cfg_sha = compute_config_sha256(def_data["provenance"]["effective_config"])
            def_data["provenance"]["config_sha256"] = def_cfg_sha
            sf.write_text(json.dumps(def_data), encoding="utf-8")
            status, problems = check(def_cfg_sha)
            self.assertEqual(status, "broken")
            self.assertIn("expected 32", "\n".join(problems))

            # Partial failure with valid timing/throughput stays complete.
            part_data = json.loads(json.dumps(base))
            part_data["concurrency_sweep"]["end-to-end"][0].update(succeeded=3, failed=1, success_rate=0.75)
            sf.write_text(json.dumps(part_data), encoding="utf-8")
            self.assertEqual(check(), ("complete", []))

            # success_rate consistency: 4/4 marked 0.0 -> broken; 4/4 marked 1.0 -> complete; 2/3 marked 0.6667 -> complete.
            bad_sr = json.loads(json.dumps(base))
            bad_sr["concurrency_sweep"]["end-to-end"][0]["success_rate"] = 0.0
            sf.write_text(json.dumps(bad_sr), encoding="utf-8")
            st, probs = check()
            self.assertEqual(st, "broken")
            self.assertIn("success_rate=0.0", "\n".join(probs))

            ok_sr = json.loads(json.dumps(base))
            ok_sr["concurrency_sweep"]["end-to-end"][0].update(total_requests=3, succeeded=2, failed=1, success_rate=0.6667)
            ok_sr["provenance"]["effective_config"]["requests_per_level"] = 3
            ok_sha = compute_config_sha256(ok_sr["provenance"]["effective_config"])
            ok_sr["provenance"]["config_sha256"] = ok_sha
            sf.write_text(json.dumps(ok_sr), encoding="utf-8")
            self.assertEqual(check(ok_sha), ("complete", []))

    def test_r1_03_invalid_and_whitespace_words_rejected_in_http_sweep(self):
        from types import SimpleNamespace
        from src.asr.cohere_vllm import parse_openai_verbose_words

        with self.assertRaises(ValueError):
            parse_openai_verbose_words({"words": [{"word": None, "start": 0.1, "end": 0.2}]})
        with self.assertRaises(ValueError):
            parse_openai_verbose_words({"words": [{"word": 123, "start": 0.1, "end": 0.2}]})
        self.assertEqual(
            parse_openai_verbose_words({"words": [{"word": "   ", "start": 0.1, "end": 0.2}]}),
            [],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            tone = root / "tone.wav"
            silent = root / "silent.wav"
            _write_tone_wav(tone, seconds=1.0)
            _write_silent_wav(silent, seconds=1.0)

            for mode in ("asr-only", "end-to-end"):
                for val in (None, "   "):
                    with self.subTest(mode=mode, word=val):
                        resp = SimpleNamespace(
                            raise_for_status=lambda: None,
                            json=lambda v=val: {"text": "", "words": [{"word": v, "start": 0.1, "end": 0.2}]},
                        )
                        with (
                            patch("requests.post", return_value=resp),
                            patch(
                                "scripts.gpu_benchmark.run_senko_diarization",
                                return_value={"selected_turns": [{"start": 0.0, "end": 1.0, "speaker": "S0"}]},
                            ),
                        ):
                            row = run_concurrency_sweep(
                                tone,
                                1.0,
                                [1],
                                diarizer=object(),
                                modes=[mode],
                                requests_per_level=2,
                                gpu_hourly_cost=12.0,
                                gpu_query_fn=lambda: None,
                            )[mode][0]
                        self.assertEqual(row["succeeded"], 0)
                        self.assertEqual(row["failed"], 2)
                        self.assertEqual(row["audio_hours_per_wall_hour"], 0.0)
                        self.assertIsNone(row["cost_per_audio_hour"])

                # Legitimate silent WAV and non-speech marker still pass.
                for label, wav_path, payload in (
                    ("silent", silent, {"text": "", "words": []}),
                    ("marker", tone, {"text": "[laughter]", "words": [{"word": "[laughter]", "start": 0.1, "end": 0.5}]}),
                ):
                    with self.subTest(mode=mode, case=label):
                        resp = SimpleNamespace(raise_for_status=lambda: None, json=lambda p=payload: p)
                        with (
                            patch("requests.post", return_value=resp),
                            patch(
                                "scripts.gpu_benchmark.run_senko_diarization",
                                return_value={"selected_turns": [{"start": 0.0, "end": 1.0, "speaker": "S0"}]},
                            ),
                        ):
                            row = run_concurrency_sweep(
                                wav_path,
                                1.0,
                                [1],
                                diarizer=object(),
                                modes=[mode],
                                requests_per_level=2,
                                gpu_query_fn=lambda: None,
                            )[mode][0]
                        self.assertEqual(row["succeeded"], 2)
                        self.assertEqual(row["failed"], 0)

    def test_r1_04_vllm_senko_cuda_device_enforced_in_cli_and_group_status(self):
        from scripts.gpu_benchmark import expected_config_for_argv, group_status
        import contextlib
        import hashlib
        import io
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            wav = root / "smoke.wav"
            _write_tone_wav(wav, seconds=1.0)
            audio_sha = hashlib.sha256(wav.read_bytes()).hexdigest()

            for label, actual_dev, expect_ok in (
                ("cuda", "cuda", True),
                ("cpu_mismatch", "cpu", False),
                ("auto_cuda", "cuda", True),
                ("auto_fallback", "cpu", False),
                ("unreadable_none", None, False),
            ):
                with self.subTest(case=label):
                    gdir = root / label
                    gdir.mkdir()
                    sf = gdir / "summary.json"
                    argv = [
                        "--backend", "cohere-2b-vllm-senko",
                        "--audio", str(wav),
                        "--no-allow-online",
                        "--senko-device", "cuda",
                        "--warmup-runs", "0",
                        "--measure-runs", "1",
                        "--out", str(sf),
                    ]
                    if label.startswith("auto_"):
                        argv[argv.index("--senko-device") + 1] = "auto"
                    _, cfg_sha = expected_config_for_argv(argv)
                    mock_diar = SimpleNamespace(device=actual_dev)
                    ctx = (
                        patch("scripts.gpu_benchmark.transcribe_cohere_vllm_http", return_value=dict(text="hi", words=[dict(text="hi", start=0.1, end=0.4)], asr_non_punct_chars=2, alignment_fallbacks=[], asr_seconds=0.01)),
                        patch("scripts.gpu_benchmark.load_senko_diarizer", return_value=(mock_diar, "cuda", 0.05)),
                        patch("scripts.gpu_benchmark.run_senko_diarization", return_value=dict(diarization_seconds=0.01, selected_turns=[dict(start=0.0, end=1.0, speaker="S0")], senko_version="0.1.0")),
                        patch("scripts.gpu_benchmark.GpuTelemetryMonitor", _NoTelemetry),
                        patch("scripts.gpu_benchmark._read_cuda_peak_vram", return_value=(None, None)),
                        patch.object(sys, "argv", ["gpu_benchmark.py", *argv]),
                        contextlib.redirect_stdout(io.StringIO()),
                    )
                    if expect_ok:
                        with ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5], ctx[6]:
                            gpu_benchmark_main()
                        data = json.loads(sf.read_text(encoding="utf-8"))
                        self.assertIsNone(data["devices"]["asr_parameter_devices"])
                        self.assertEqual(data["devices"]["senko_device_actual"], "cuda")
                        self.assertEqual(
                            group_status(
                                gdir,
                                backend="cohere-2b-vllm-senko",
                                audio=wav.name,
                                expected_audio_sha256=audio_sha,
                                expected_config_sha256=cfg_sha,
                                expected_runs=(1,),
                                require_predictions=False,
                            ),
                            ("complete", []),
                        )
                        # Tampering senko_device_actual to cpu or None must fail group_status
                        for bad in ("cpu", None):
                            tampered = json.loads(json.dumps(data))
                            tampered["devices"]["senko_device_actual"] = bad
                            sf.write_text(json.dumps(tampered), encoding="utf-8")
                            st, _ = group_status(
                                gdir,
                                backend="cohere-2b-vllm-senko",
                                audio=wav.name,
                                expected_audio_sha256=audio_sha,
                                expected_config_sha256=cfg_sha,
                                expected_runs=(1,),
                                require_predictions=False,
                            )
                            self.assertEqual(st, "broken")
                    else:
                        with self.assertRaises(RuntimeError):
                            with ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5], ctx[6]:
                                gpu_benchmark_main()
                        self.assertFalse(sf.exists())

    def test_c_pre_01_start_vllm_rejects_missing_docker_and_unreachable_daemon(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            hf_dir = td / "hf_should_not_exist"

            # Missing docker CLI -> exit 127 before creating HF_HOME
            no_docker_bin = td / "no_docker"
            no_docker_bin.mkdir()
            for tool in ("bash", "dirname", "mkdir", "grep", "cat"):
                src = shutil.which(tool)
                if src:
                    (no_docker_bin / tool).symlink_to(src)
            env_missing = {
                "PATH": str(no_docker_bin),
                "PYTHON_BIN": sys.executable,
                "REQUIRE_CUDA": "0",
                "HF_HOME": str(hf_dir),
                "VLLM_ENV_CHECK_OUT": str(td / "env_missing.json"),
            }
            r_missing = subprocess.run(
                ["bash", "deploy/cuda/start_vllm_cohere.sh"],
                cwd=str(REPO_ROOT),
                env=env_missing,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_missing.returncode, 127)
            self.assertIn("docker CLI not found", r_missing.stderr)
            self.assertFalse(hf_dir.exists())

            # Unreachable Docker daemon -> exit 1 before creating HF_HOME or rm/run
            bad_daemon_bin = td / "bad_daemon"
            bad_daemon_bin.mkdir()
            docker_log = td / "docker_calls.log"
            fake_docker = bad_daemon_bin / "docker"
            fake_docker.write_text(
                f"#!/usr/bin/env bash\n"
                f'echo "$*" >> "{docker_log}"\n'
                f'if [ "$1" = "info" ]; then exit 1; fi\n'
                f"exit 99\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            env_daemon = {
                "PATH": f"{bad_daemon_bin}:/usr/bin:/bin:/usr/local/bin",
                "PYTHON_BIN": sys.executable,
                "REQUIRE_CUDA": "0",
                "HF_HOME": str(hf_dir),
                "VLLM_ENV_CHECK_OUT": str(td / "env_daemon.json"),
            }
            r_daemon = subprocess.run(
                ["bash", "deploy/cuda/start_vllm_cohere.sh"],
                cwd=str(REPO_ROOT),
                env=env_daemon,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_daemon.returncode, 1)
            self.assertIn("Docker daemon is unreachable", r_daemon.stderr)
            self.assertFalse(hf_dir.exists())
            self.assertEqual(docker_log.read_text(encoding="utf-8").splitlines(), ["info"])

            # C-PRE-R1-02: Existing same-name container -> exit 1, NO rm, NO run, HF_HOME not created
            for case_name, ps_body in (
                ("same_name_exists", 'if [ "$1" = "ps" ]; then echo "cohere-asr-vllm"; exit 0; fi'),
                ("ps_list_fails", 'if [ "$1" = "ps" ]; then exit 1; fi'),
            ):
                with self.subTest(case=case_name):
                    c_bin = td / case_name
                    c_bin.mkdir()
                    c_log = td / f"{case_name}.log"
                    c_docker = c_bin / "docker"
                    c_docker.write_text(
                        f"#!/usr/bin/env bash\n"
                        f'echo "$*" >> "{c_log}"\n'
                        f'if [ "$1" = "info" ]; then exit 0; fi\n'
                        f"{ps_body}\n"
                        f"exit 99\n",
                        encoding="utf-8",
                    )
                    c_docker.chmod(0o755)
                    res_c = subprocess.run(
                        ["bash", "deploy/cuda/start_vllm_cohere.sh"],
                        cwd=str(REPO_ROOT),
                        env={
                            "PATH": f"{c_bin}:/usr/bin:/bin:/usr/local/bin",
                            "PYTHON_BIN": sys.executable,
                            "REQUIRE_CUDA": "0",
                            "HF_HOME": str(hf_dir),
                            "VLLM_ENV_CHECK_OUT": str(td / f"env_{case_name}.json"),
                        },
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(res_c.returncode, 1)
                    self.assertFalse(hf_dir.exists())
                    logged = c_log.read_text(encoding="utf-8")
                    self.assertNotIn("rm ", logged)
                    self.assertNotIn("run ", logged)

            # C-PRE-R1-03: Offline mode rejects missing local image, and passes --pull=never + offline envs when present
            off_bin = td / "offline_missing_img"
            off_bin.mkdir()
            off_log = td / "offline_missing_img.log"
            off_docker = off_bin / "docker"
            off_docker.write_text(
                f"#!/usr/bin/env bash\n"
                f'echo "$*" >> "{off_log}"\n'
                f'case "$1" in\n'
                f"  info) exit 0 ;;\n"
                f'  ps) echo "" ;;\n'
                f"  image) exit 1 ;;\n"
                f"  *) exit 99 ;;\n"
                f"esac\n",
                encoding="utf-8",
            )
            off_docker.chmod(0o755)
            r_miss_img = subprocess.run(
                ["bash", "deploy/cuda/start_vllm_cohere.sh"],
                cwd=str(REPO_ROOT),
                env={
                    "PATH": f"{off_bin}:/usr/bin:/bin:/usr/local/bin",
                    "PYTHON_BIN": sys.executable,
                    "REQUIRE_CUDA": "0",
                    "HF_HUB_OFFLINE": "1",
                    "HF_HOME": str(hf_dir),
                    "VLLM_ENV_CHECK_OUT": str(td / "env_miss_img.json"),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_miss_img.returncode, 1)
            self.assertIn("local image", r_miss_img.stderr)
            self.assertFalse(hf_dir.exists())
            self.assertNotIn("run ", off_log.read_text(encoding="utf-8"))

            ok_bin = td / "offline_ok_img"
            ok_bin.mkdir()
            ok_log = td / "offline_ok_img.log"
            names = td / "container_names"
            names.write_text("smoke1vllm\n", encoding="utf-8")
            ok_docker = ok_bin / "docker"
            ok_docker.write_text(
                f"#!/usr/bin/env bash\n"
                f'echo "$*" >> "{ok_log}"\n'
                f'case "$1" in\n'
                f"  info) exit 0 ;;\n"
                f'  ps) cat "{names}" ;;\n'
                f"  image) exit 0 ;;\n"
                f'  run) echo "$4" >> "{names}"; echo "fake-cid" ;;\n'
                f'  inspect) echo "true" ;;\n'
                f"  *) exit 0 ;;\n"
                f"esac\n",
                encoding="utf-8",
            )
            ok_docker.chmod(0o755)
            fake_curl = ok_bin / "curl"
            fake_curl.write_text(
                '#!/usr/bin/env bash\n'
                'if [[ "$*" == *"/v1/models"* ]]; then echo \'{"data":[{"id":"cohere"}]}\'; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            fake_curl.chmod(0o755)
            ok_hf = td / "hf_ok"

            def launch(name: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    ["bash", "deploy/cuda/start_vllm_cohere.sh"],
                    cwd=str(REPO_ROOT),
                    env={
                        "PATH": f"{ok_bin}:/usr/bin:/bin:/usr/local/bin",
                        "PYTHON_BIN": sys.executable,
                        "REQUIRE_CUDA": "0",
                        "HF_HUB_OFFLINE": "1",
                        "HF_HOME": str(ok_hf),
                        "VLLM_CONTAINER_NAME": name,
                        "VLLM_ENV_CHECK_OUT": str(td / "env_ok_img.json"),
                    },
                    capture_output=True,
                    text=True,
                    check=False,
                )

            # A dot in a container name is literal. Stopped names persist across slices.
            r_ok_off = launch("smoke.vllm")
            self.assertEqual(r_ok_off.returncode, 0, msg=r_ok_off.stderr + r_ok_off.stdout)
            ok_run_line = next(line for line in ok_log.read_text(encoding="utf-8").splitlines() if line.startswith("run "))
            self.assertIn("--pull=never", ok_run_line)
            self.assertIn("-e HF_HUB_OFFLINE=1", ok_run_line)
            self.assertIn("-e TRANSFORMERS_OFFLINE=1", ok_run_line)
            self.assertIn(f"-v {ok_hf}:/root/.cache/huggingface", ok_run_line)
            self.assertEqual(launch("smoke.vllm").returncode, 1)
            second = launch("short.vllm")
            self.assertEqual(second.returncode, 0, msg=second.stderr)
            self.assertEqual(names.read_text().splitlines(), ["smoke1vllm", "smoke.vllm", "short.vllm"])
            self.assertFalse(any(line.startswith("rm ") for line in ok_log.read_text().splitlines()))

    def test_c_pre_02_offline_missing_cache_fails_without_online_fallback(self):
        from src.asr.cohere_vllm import load_cohere_transformers_cuda

        calls: list[bool] = []

        class _FakeAutoProcessor:
            @classmethod
            def from_pretrained(cls, repo, *, local_files_only=False, **kwargs):
                calls.append(bool(local_files_only))
                raise FileNotFoundError("offline cache miss")

        class _FakeTorch:
            bfloat16 = "bfloat16"
            float16 = "float16"
            float32 = "float32"

            class cuda:
                @staticmethod
                def is_available():
                    return True

        from types import SimpleNamespace
        fake_transformers = SimpleNamespace(
            AutoModelForSpeechSeq2Seq=object,
            AutoProcessor=_FakeAutoProcessor,
            CohereAsrV2ForConditionalGeneration=object,
        )
        with patch.dict(sys.modules, {"torch": _FakeTorch, "transformers": fake_transformers}):
            with self.assertRaises(FileNotFoundError):
                load_cohere_transformers_cuda("CohereLabs/cohere-transcribe-2.0", local_files_only=True)
        # Never silently retried online (local_files_only=False)
        self.assertEqual(calls, [True])

    def test_c_pre_03_single_request_12_group_matrix(self):
        helpers = self._extract_runbook_helpers()
        slices = ("smoke_45s", "short_4m", "overlap_3m", "medium_25m")
        backends = ("cohere-nano-cuda-senko", "cohere-2b-cuda-senko", "cohere-2b-vllm-senko")
        with tempfile.TemporaryDirectory() as tmpdir:
            sim = Path(tmpdir) / "sim"
            (sim / "data" / "public" / "aishell4" / "audio").mkdir(parents=True)
            (sim / "data" / "public" / "aishell4" / "gt").mkdir(parents=True)
            for s in slices:
                _write_tone_wav(sim / "data" / "public" / "aishell4" / "audio" / f"{s}.wav", seconds=1.0)
                _write_synthetic_gt(sim / "data" / "public" / "aishell4" / "gt" / f"{s}_gt.json", seconds=1.0)
            (sim / "configs").symlink_to(REPO_ROOT / "configs", target_is_directory=True)
            out_dir = sim / "out"
            out_dir.mkdir()
            calls_log = sim / "calls.jsonl"
            stub_bin = sim / "bin"
            stub_bin.mkdir()
            stub_py = stub_bin / "python"
            stub_py.write_text(
                f"""#!{sys.executable}
import json, sys
from pathlib import Path
args = sys.argv[1:]
if args and args[0] == "-":
    gdir = Path(args[1])
    print("complete" if (gdir / ".mock_done").exists() else "absent")
elif args and args[0] == "scripts/gpu_benchmark.py":
    out_p = Path(args[args.index("--out") + 1])
    out_p.parent.mkdir(parents=True, exist_ok=True)
    (out_p.parent / ".mock_done").write_text("ok", encoding="utf-8")
    with Path({str(calls_log)!r}).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(args[1:]) + "\\n")
elif args and args[0] == "scripts/score.py":
    pass
else:
    raise SystemExit(f"unexpected: {{args!r}}")
""",
                encoding="utf-8",
            )
            stub_py.chmod(0o755)
            cmds = "\n".join(f"run_p006c_single {b} {s}" for s in slices for b in backends)
            env = {**os.environ, "PATH": f"{stub_bin}:{os.environ['PATH']}", "OUT": str(out_dir)}
            res = subprocess.run(
                ["bash", "-c", f"set -eu\n{helpers}\n{cmds}"],
                cwd=str(sim),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            rows = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 12)
            out_paths = [r[r.index("--out") + 1] for r in rows]
            self.assertEqual(len(set(out_paths)), 12)
            for idx, r in enumerate(rows):
                exp_slice = slices[idx // 3]
                exp_backend = backends[idx % 3]
                self.assertEqual(r[r.index("--backend") + 1], exp_backend)
                self.assertIn(f"{exp_slice}.wav", r[r.index("--audio") + 1])
                self.assertIn("--no-cohere-guard", r)
                self.assertEqual(r[r.index("--senko-device") + 1], "cuda")
                self.assertEqual(r[r.index("--warmup-runs") + 1], "1")
                self.assertEqual(r[r.index("--measure-runs") + 1], "1")
                self.assertIn("--save-predictions", r)

    def test_c_pre_04_concurrency_probe_8_and_full_16_matrix(self):
        helpers = self._extract_runbook_helpers()
        with tempfile.TemporaryDirectory() as tmpdir:
            sim = Path(tmpdir) / "sim"
            (sim / "data" / "public" / "aishell4" / "audio").mkdir(parents=True)
            (sim / "data" / "public" / "aishell4" / "gt").mkdir(parents=True)
            for s in ("smoke_45s", "short_4m"):
                _write_tone_wav(sim / "data" / "public" / "aishell4" / "audio" / f"{s}.wav", seconds=1.0)
                _write_synthetic_gt(sim / "data" / "public" / "aishell4" / "gt" / f"{s}_gt.json", seconds=1.0)
            (sim / "configs").symlink_to(REPO_ROOT / "configs", target_is_directory=True)
            out_dir = sim / "out"
            out_dir.mkdir()
            calls_log = sim / "calls.jsonl"
            stub_bin = sim / "bin"
            stub_bin.mkdir()
            stub_py = stub_bin / "python"
            stub_py.write_text(
                f"""#!{sys.executable}
import json, sys
from pathlib import Path
args = sys.argv[1:]
if args and args[0] == "-":
    gdir = Path(args[1])
    print("complete" if (gdir / ".mock_done").exists() else "absent")
elif args and args[0] == "scripts/gpu_benchmark.py":
    out_p = Path(args[args.index("--out") + 1])
    out_p.parent.mkdir(parents=True, exist_ok=True)
    (out_p.parent / ".mock_done").write_text("ok", encoding="utf-8")
    with Path({str(calls_log)!r}).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(args[1:]) + "\\n")
else:
    raise SystemExit(f"unexpected: {{args!r}}")
""",
                encoding="utf-8",
            )
            stub_py.chmod(0o755)
            lines = []
            for mode in ("asr-only", "end-to-end"):
                for lvl, req in ((1, 2), (4, 8), (8, 16), (16, 32)):
                    lines.append(f"run_p006c_level probe smoke_45s {mode} {lvl} {req} 12.0")
            for s in ("smoke_45s", "short_4m"):
                for mode in ("asr-only", "end-to-end"):
                    for lvl, req in ((1, 32), (4, 32), (8, 32), (16, 64)):
                        lines.append(f"run_p006c_level full {s} {mode} {lvl} {req} 12.0")
            env = {**os.environ, "PATH": f"{stub_bin}:{os.environ['PATH']}", "OUT": str(out_dir)}
            res = subprocess.run(
                ["bash", "-c", f"set -eu\n{helpers}\n" + "\n".join(lines)],
                cwd=str(sim),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            rows = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 24)
            out_paths = [r[r.index("--out") + 1] for r in rows]
            self.assertEqual(len(set(out_paths)), 24)
            probe_rows = rows[:8]
            full_rows = rows[8:]
            self.assertEqual(sum(int(r[r.index("--requests-per-level") + 1]) for r in probe_rows), 116)
            self.assertEqual(sum(int(r[r.index("--requests-per-level") + 1]) for r in full_rows), 640)
            for r in rows:
                self.assertEqual(r[r.index("--backend") + 1], "cohere-2b-vllm-senko")

    def test_c_pre_05_stop_loss_halts_escalation_and_verifies_archive_sha256(self):
        import hashlib
        import tarfile

        helpers = self._extract_runbook_helpers()
        with tempfile.TemporaryDirectory() as tmpdir:
            sim = Path(tmpdir) / "sim"
            (sim / "data" / "public" / "aishell4" / "audio").mkdir(parents=True)
            (sim / "data" / "public" / "aishell4" / "gt").mkdir(parents=True)
            _write_tone_wav(sim / "data" / "public" / "aishell4" / "audio" / "smoke_45s.wav", seconds=1.0)
            _write_synthetic_gt(sim / "data" / "public" / "aishell4" / "gt" / "smoke_45s_gt.json", seconds=1.0)
            (sim / "configs").symlink_to(REPO_ROOT / "configs", target_is_directory=True)
            out_dir = sim / "out"
            out_dir.mkdir()
            calls_log = sim / "calls.log"
            stub_bin = sim / "bin"
            stub_bin.mkdir()
            stub_py = stub_bin / "python"
            stub_py.write_text(
                f"""#!{sys.executable}
import contextlib, io, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path({str(REPO_ROOT)!r})
CALLS = Path({str(calls_log)!r})
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

args = sys.argv[1:]
if args and args[0] == "-":
    code = sys.stdin.read()
    sys.argv = args
    exec(compile(code, "<runbook_helper>", "exec"), {{"__name__": "__main__"}})
elif args and args[0] == "scripts/gpu_benchmark.py":
    level = int(args[args.index("--concurrency") + 1])
    with CALLS.open("a", encoding="utf-8") as fh:
        fh.write(f"bench c{{level}}\\n")
    import scripts.gpu_benchmark as g
    import test_gpu_benchmark as t
    def fake_http(*_a, **_kw):
        if level == 4:
            # First two calls are warmup + single measured run (succeed); concurrency requests fail
            fake_http.n += 1
            if fake_http.n > 2:
                raise RuntimeError("mock c4 failure")
        return dict(text="hi", words=[dict(text="hi", start=0.1, end=0.4)], asr_non_punct_chars=2, alignment_fallbacks=[], asr_seconds=0.01)
    fake_http.n = 0
    with (
        patch.object(g, "transcribe_cohere_vllm_http", side_effect=fake_http),
        patch.object(g, "load_senko_diarizer", return_value=(SimpleNamespace(device="cuda"), "cuda", 0.05)),
        patch.object(g, "run_senko_diarization", return_value=dict(diarization_seconds=0.01, selected_turns=[dict(start=0.0, end=1.0, speaker="S0")], senko_version="0.1.0")),
        patch.object(g, "GpuTelemetryMonitor", t._NoTelemetry),
        patch.object(g, "_read_cuda_peak_vram", return_value=(None, None)),
        patch.object(sys, "argv", ["gpu_benchmark.py", *args[1:]]),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        g.main()
else:
    raise SystemExit(f"unexpected: {{args!r}}")
""",
                encoding="utf-8",
            )
            stub_py.chmod(0o755)
            env = {**os.environ, "PATH": f"{stub_bin}:{os.environ['PATH']}", "OUT": str(out_dir)}

            # C-PRE-R1-01: real helper + real CLI; c1 passes, c4 all-failed returns non-zero ON FIRST CALL, c8 never runs
            res = subprocess.run(
                [
                    "bash",
                    "-c",
                    f"set -eu\n{helpers}\n"
                    "run_p006c_level probe smoke_45s asr-only 1 2 12.0\n"
                    "run_p006c_level probe smoke_45s asr-only 4 8 12.0\n"
                    "run_p006c_level probe smoke_45s asr-only 8 16 12.0\n",
                ],
                cwd=str(sim),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("post-run validation failed", res.stderr)
            calls = calls_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(calls, ["bench c1", "bench c4"])
            self.assertNotIn("bench c8", calls)

            c4_sum = out_dir / "conc_probe_smoke_45s_asr-only_c4" / "summary.json"
            c4_data = json.loads(c4_sum.read_text(encoding="utf-8"))
            c4_row = c4_data["concurrency_sweep"]["asr-only"][0]
            self.assertEqual((c4_row["succeeded"], c4_row["failed"]), (0, 8))
            c4_bytes = c4_sum.read_bytes()

            # Replaying c4 refuses to overwrite and does not call benchmark again
            res_replay = subprocess.run(
                ["bash", "-c", f"set -eu\n{helpers}\nrun_p006c_level probe smoke_45s asr-only 4 8 12.0\n"],
                cwd=str(sim),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_replay.returncode, 0)
            self.assertIn("STOP broken", res_replay.stderr)
            self.assertEqual(c4_sum.read_bytes(), c4_bytes)
            self.assertEqual(calls_log.read_text(encoding="utf-8").splitlines(), ["bench c1", "bench c4"])

            # Pack completed c1 results, verify SHA-256 on retrieval, reject tampered archive
            archive = sim / "p006c_partial.tar.gz"
            with tarfile.open(archive, "w:gz") as tf:
                tf.add(out_dir / "conc_probe_smoke_45s_asr-only_c1", arcname="conc_probe_smoke_45s_asr-only_c1")
            expected_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
            retrieved = sim / "retrieved.tar.gz"
            shutil.copy2(archive, retrieved)
            self.assertEqual(hashlib.sha256(retrieved.read_bytes()).hexdigest(), expected_sha)
            retrieved.write_bytes(retrieved.read_bytes() + b"\x00")
            self.assertNotEqual(hashlib.sha256(retrieved.read_bytes()).hexdigest(), expected_sha)


if __name__ == "__main__":
    unittest.main()
