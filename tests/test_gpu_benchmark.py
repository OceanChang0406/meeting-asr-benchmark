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
                ["bash", "deploy/cuda/run_gputw_benchmark.sh", str(res_dir), "echo", "benchmark-ok"],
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
            req_proc = subprocess.run(
                ["bash", "deploy/cuda/run_gputw_benchmark.sh", str(req_dir), "echo", "should-not-run"],
                cwd=str(REPO_ROOT),
                env={
                    "PATH": "/usr/bin:/bin:/usr/local/bin",
                    "PYTHON_BIN": sys.executable,
                    "HF_HOME": str(hf_dir),
                    "AUTO_SHUTDOWN": "1",
                    "DRY_RUN_SHUTDOWN": "1",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(req_proc.returncode, 0)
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


if __name__ == "__main__":
    unittest.main()
