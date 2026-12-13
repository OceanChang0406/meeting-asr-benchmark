import json
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from deploy.cuda.check_env import evaluate_gpu_compatibility, main as check_env_main
from scripts.gpu_benchmark import (
    GpuTelemetryMonitor,
    PersistentBenchmarkRunner,
    compute_percentile,
    compute_throughput_and_cost,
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


if __name__ == "__main__":
    unittest.main()
