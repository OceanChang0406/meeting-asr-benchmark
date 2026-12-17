"""Unified GPU benchmark & concurrency harness for cold/warm latency, telemetry, and cost.

Separates one-time Cold Model Load from Warm Inference loops, provides a background
nvidia-smi telemetry sampler, and benchmarks both ASR-only and End-to-End concurrency.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import threading
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.cuda.check_env import collect_env_report
from scripts.benchmark import (
    add_cohere_guard_args,
    cohere_guard_effective_config,
    load_dotenv,
    load_yaml_defaults,
    resolve_cohere_guard,
    validate_yaml_defaults,
)
from src.alignment.aligner import align_words_to_turns
from src.asr.cohere_guard import GuardThresholds
from src.asr.cohere_mlx import clear_mlx_cache, load_cohere_mlx_model, transcribe_cohere_mlx
from src.asr.cohere_vllm import (
    load_cohere_transformers_cuda,
    transformers_revision,
    transcribe_cohere_transformers_cuda,
    transcribe_cohere_vllm_http,
)
from src.asr.vibevoice_mlx import load_vibevoice_mlx_model, transcribe_vibevoice_mlx
from src.diarization.pyannote_runner import (
    PYANNOTE_COMMUNITY_REPO,
    load_pyannote_pipeline,
    run_pyannote_diarization,
)
from src.diarization.senko_runner import load_senko_diarizer, run_senko_diarization
from src.eval.aishell4 import gt_pairing_problems
from src.eval.metrics import (
    _turns_to_full_text,
    compute_cer,
    compute_cpcer,
    compute_der,
    load_diarization_turns_from_benchmark_json,
    load_turns_from_benchmark_json,
)
from src.eval.provenance import collect_provenance
from src.pipeline.fast import (
    MODELS,
    _build_aligned_result,
    get_peak_mlx_bytes,
    safe_package_version,
)
from src.pipeline.hybrid import (
    DEFAULT_FALLBACK_MERGE_GAP,
    DEFAULT_FALLBACK_PAD_SEC,
    DEFAULT_HYBRID_MER_COS,
    DEFAULT_MAX_FALLBACK_RATIO,
    DEFAULT_MAX_WINDOW_SECONDS,
    DEFAULT_MIN_WINDOW_OVERLAP_SEC,
    DEFAULT_OVERLAP_MIN_SEC,
    run_hybrid_cohere_vibevoice,
)


def compute_percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a non-empty list."""
    if not values:
        raise ValueError("Cannot compute percentile of empty list")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return round(ordered[low], 4)
    frac = rank - low
    return round(ordered[low] * (1.0 - frac) + ordered[high] * frac, 4)


def summarize_latencies(latencies: list[float]) -> dict[str, float]:
    """Return min, mean, p50, p95, p99, max latencies in seconds."""
    if not latencies:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "min": round(min(latencies), 4),
        "mean": round(mean(latencies), 4),
        "p50": compute_percentile(latencies, 50.0),
        "p95": compute_percentile(latencies, 95.0),
        "p99": compute_percentile(latencies, 99.0),
        "max": round(max(latencies), 4),
    }


def compute_throughput_and_cost(
    *,
    total_audio_seconds: float,
    wall_clock_seconds: float,
    gpu_hourly_cost: float | None = None,
) -> dict[str, float | None]:
    """Compute audio_hours_per_wall_hour and optional cost_per_audio_hour."""
    if wall_clock_seconds <= 0.0 or total_audio_seconds <= 0.0:
        return {"audio_hours_per_wall_hour": 0.0, "cost_per_audio_hour": None}
    throughput = total_audio_seconds / wall_clock_seconds
    cost_per_hr = (
        round(gpu_hourly_cost / throughput, 4)
        if gpu_hourly_cost is not None and throughput > 0.0
        else None
    )
    return {
        "audio_hours_per_wall_hour": round(throughput, 4),
        "cost_per_audio_hour": cost_per_hr,
    }


def _query_nvidia_smi_snapshot() -> dict[str, float] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        util_s, mem_mib_s = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "gpu_utilization_pct": float(util_s),
            "memory_used_bytes": int(float(mem_mib_s) * 1024 * 1024),
        }
    except Exception:
        return None


class GpuTelemetryMonitor:
    """Poll GPU utilization and VRAM periodically in a background thread."""

    def __init__(
        self,
        poll_interval: float = 0.5,
        query_fn: Callable[[], dict[str, float] | None] | None = None,
    ) -> None:
        self.poll_interval = poll_interval
        self._query_fn = query_fn or _query_nvidia_smi_snapshot
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[dict[str, float]] = []

    def start(self) -> None:
        first = self._query_fn()
        if first is not None:
            self._samples.append(first)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval):
            snap = self._query_fn()
            if snap is not None:
                self._samples.append(snap)

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.poll_interval * 2))
        if not self._samples:
            return {
                "sample_count": 0,
                "gpu_util_avg_pct": None,
                "gpu_util_p95_pct": None,
                "gpu_util_max_pct": None,
                "vram_used_avg_bytes": None,
                "vram_used_max_bytes": None,
            }
        utils = [float(s["gpu_utilization_pct"]) for s in self._samples]
        mems = [int(s["memory_used_bytes"]) for s in self._samples]
        return {
            "sample_count": len(self._samples),
            "gpu_util_avg_pct": round(mean(utils), 2),
            "gpu_util_p95_pct": round(compute_percentile(utils, 95.0), 2),
            "gpu_util_max_pct": round(max(utils), 2),
            "vram_used_avg_bytes": int(mean(mems)),
            "vram_used_max_bytes": int(max(mems)),
        }


class PersistentBenchmarkRunner:
    """Loads ASR + Diarizer weights once and reuses them cleanly across warm benchmark iterations."""

    def __init__(
        self,
        *,
        backend: str,
        transcript_mode: str = "clean",
        senko_segments: str = "merged",
        senko_mer_cos: float | None = DEFAULT_HYBRID_MER_COS,
        senko_device: str = "auto",
        pyannote_mode: str = "exclusive",
        pyannote_device: str = "auto",
        vllm_url: str = "http://127.0.0.1:8000",
        vllm_model: str = "cohere",
        overlap_min_sec: float = DEFAULT_OVERLAP_MIN_SEC,
        fallback_pad_sec: float = DEFAULT_FALLBACK_PAD_SEC,
        fallback_merge_gap: float = DEFAULT_FALLBACK_MERGE_GAP,
        min_window_overlap_sec: float = DEFAULT_MIN_WINDOW_OVERLAP_SEC,
        max_window_seconds: float = DEFAULT_MAX_WINDOW_SECONDS,
        max_fallback_ratio: float = DEFAULT_MAX_FALLBACK_RATIO,
        local_files_only: bool = True,
        cohere_guard: GuardThresholds | None = None,
    ) -> None:
        self.backend = backend
        self.transcript_mode = transcript_mode
        self.senko_segments = senko_segments
        self.senko_mer_cos = senko_mer_cos
        self.senko_device = senko_device
        self.pyannote_mode = pyannote_mode
        self.pyannote_device = pyannote_device
        self.vllm_url = vllm_url
        self.vllm_model = vllm_model
        self.overlap_min_sec = overlap_min_sec
        self.fallback_pad_sec = fallback_pad_sec
        self.fallback_merge_gap = fallback_merge_gap
        self.min_window_overlap_sec = min_window_overlap_sec
        self.max_window_seconds = max_window_seconds
        self.max_fallback_ratio = max_fallback_ratio
        self.local_files_only = local_files_only
        self.cohere_guard = cohere_guard

        self._loaded = False
        self._asr_model: Any = None
        self._asr_processor: Any = None
        self._asr_label: str = ""
        self._asr_rev: str | None = None
        self._diarizer: Any = None
        self._diarizer_device_used: str = ""
        self._asr_devices: list[str] | None = None
        self._senko_device_actual: str | None = None
        self._asr_setup_seconds = 0.0
        self._diarizer_setup_seconds = 0.0
        self.cold_load_seconds = 0.0

    def load(self) -> float:
        """Load target backend weights once and return total cold setup seconds."""
        if self._loaded:
            return self.cold_load_seconds

        repo, rev = MODELS[self.backend]
        self._asr_label = repo
        self._asr_rev = rev

        if self.backend == "vibevoice":
            model, resolved_rev, t_asr = load_vibevoice_mlx_model(
                repo, rev, local_files_only=self.local_files_only
            )
            self._asr_model = model
            self._asr_rev = resolved_rev
            self._asr_setup_seconds = t_asr
            self._diarizer_setup_seconds = 0.0

        elif self.backend in {"cohere-2b-cuda-senko", "cohere-nano-cuda-senko"}:
            processor, model, t_asr = load_cohere_transformers_cuda(
                repo, local_files_only=self.local_files_only
            )
            diarizer, dev_used, t_diar = load_senko_diarizer(
                device=self.senko_device, warmup=False, mer_cos=self.senko_mer_cos
            )
            self._asr_processor = processor
            self._asr_model = model
            self._asr_rev = transformers_revision(model)
            self._diarizer = diarizer
            self._diarizer_device_used = dev_used
            self._asr_devices = parameter_devices(model)
            self._senko_device_actual = getattr(diarizer, "device", None)
            self._asr_setup_seconds = t_asr
            self._diarizer_setup_seconds = t_diar

        elif self.backend == "cohere-2b-vllm-senko":
            diarizer, dev_used, t_diar = load_senko_diarizer(
                device=self.senko_device, warmup=False, mer_cos=self.senko_mer_cos
            )
            self._asr_rev = None
            self._diarizer = diarizer
            self._diarizer_device_used = dev_used
            self._asr_setup_seconds = 0.0
            self._diarizer_setup_seconds = t_diar

        elif self.backend in {"cohere-2b-senko", "cohere-nano-senko"}:
            model, resolved_rev, t_asr = load_cohere_mlx_model(
                repo, rev, local_files_only=self.local_files_only
            )
            diarizer, dev_used, t_diar = load_senko_diarizer(
                device=self.senko_device, warmup=False, mer_cos=self.senko_mer_cos
            )
            self._asr_model = model
            self._asr_rev = resolved_rev
            self._diarizer = diarizer
            self._diarizer_device_used = dev_used
            self._asr_setup_seconds = t_asr
            self._diarizer_setup_seconds = t_diar

        elif self.backend == "cohere-2b-pyannote":
            model, resolved_rev, t_asr = load_cohere_mlx_model(
                repo, rev, local_files_only=self.local_files_only
            )
            t0 = perf_counter()
            pipeline, dev_used = load_pyannote_pipeline(
                PYANNOTE_COMMUNITY_REPO, device=self.pyannote_device
            )
            t_diar = perf_counter() - t0
            self._asr_model = model
            self._asr_rev = resolved_rev
            self._diarizer = pipeline
            self._diarizer_device_used = dev_used
            self._asr_setup_seconds = t_asr
            self._diarizer_setup_seconds = t_diar

        elif self.backend == "hybrid-cohere-vibevoice":
            # Hybrid manages Fast/Slow memory swapping internally across M4/PyTorch.
            self._asr_setup_seconds = 0.0
            self._diarizer_setup_seconds = 0.0

        self.cold_load_seconds = self._asr_setup_seconds + self._diarizer_setup_seconds
        self._loaded = True
        return self.cold_load_seconds

    @property
    def diarizer(self) -> Any:
        return self._diarizer

    def device_report(self) -> dict[str, Any]:
        """Where the loaded weights really are: ASR parameter devices and the Senko device before and after load."""
        return {
            "asr_parameter_devices": self._asr_devices,
            "senko_device_requested": self.senko_device,
            "senko_device_used": self._diarizer_device_used or None,
            "senko_device_actual": self._senko_device_actual,
        }

    def run_once(self, audio: Path, audio_duration: float) -> dict[str, Any]:
        """Execute one inference pass using already-loaded weights."""
        if not self._loaded:
            self.load()

        if self.backend == "hybrid-cohere-vibevoice":
            hybrid_kwargs: dict[str, Any] = {
                "audio_duration": audio_duration,
                "transcript_mode": self.transcript_mode,
                "senko_segments": self.senko_segments,
                "senko_mer_cos": self.senko_mer_cos,
                "senko_device": self.senko_device,
                "pyannote_device": self.pyannote_device,
                "overlap_min_sec": self.overlap_min_sec,
                "fallback_pad_sec": self.fallback_pad_sec,
                "fallback_merge_gap": self.fallback_merge_gap,
                "min_window_overlap_sec": self.min_window_overlap_sec,
                "max_window_seconds": self.max_window_seconds,
                "max_fallback_ratio": self.max_fallback_ratio,
                "local_files_only": self.local_files_only,
            }
            if self.cohere_guard is not None:
                hybrid_kwargs["cohere_guard"] = self.cohere_guard
            return run_hybrid_cohere_vibevoice(audio, **hybrid_kwargs)

        if self.backend == "vibevoice":
            vv_out = transcribe_vibevoice_mlx(self._asr_model, audio)
            segments = vv_out["segments"]
            if not segments:
                raise ValueError("VibeVoice produced no structured speaker turns")
            speakers = sorted({s["speaker"] for s in segments if s["speaker"] is not None})
            return {
                "models": {self._asr_label: self._asr_rev},
                "setup_seconds": self.cold_load_seconds,
                "processing_seconds": vv_out["inference_seconds"],
                "peak_mlx_bytes": get_peak_mlx_bytes(),
                "speaker_count": len(speakers),
                "speakers": speakers,
                "unassigned_speech_segments": vv_out["unassigned_speech_segments"],
                "non_speech_events": vv_out["non_speech_events"],
                "segments_without_timestamps": vv_out["segments_without_timestamps"],
                "raw_output": vv_out["raw_output"],
                "segments": segments,
            }

        # Cohere ASR stage (all persistent Fast Mode variants)
        if self.backend in {"cohere-2b-cuda-senko", "cohere-nano-cuda-senko"}:
            cuda_kwargs: dict[str, Any] = {
                "transcript_mode": self.transcript_mode,
                "language": "zh",
            }
            if self.cohere_guard is not None:
                cuda_kwargs["cohere_guard"] = self.cohere_guard
            asr_out = transcribe_cohere_transformers_cuda(
                self._asr_processor,
                self._asr_model,
                audio,
                **cuda_kwargs,
            )
            mode_label = self.transcript_mode
        elif self.backend == "cohere-2b-vllm-senko":
            asr_out = transcribe_cohere_vllm_http(
                audio,
                base_url=self.vllm_url,
                model=self.vllm_model,
                language="zh",
            )
            mode_label = "vllm"
        else:
            mlx_kwargs: dict[str, Any] = {
                "transcript_mode": self.transcript_mode,
                "language": "zh",
            }
            if self.cohere_guard is not None:
                mlx_kwargs["cohere_guard"] = self.cohere_guard
            asr_out = transcribe_cohere_mlx(
                self._asr_model,
                audio,
                **mlx_kwargs,
            )
            mode_label = self.transcript_mode

        if self.backend == "cohere-2b-pyannote":
            t_diar = perf_counter()
            diar_out = run_pyannote_diarization(
                self._diarizer,
                audio,
                device_used=self._diarizer_device_used,
                allow_cpu_fallback=(self.pyannote_device == "auto"),
            )
            self._diarizer_device_used = diar_out["device_used"]
            diar_seconds = perf_counter() - t_diar
            selected_turns = (
                diar_out["exclusive_turns"]
                if self.pyannote_mode == "exclusive"
                else diar_out["standard_turns"]
            )
            pyannote_ver = safe_package_version("pyannote-audio")
            return _build_aligned_result(
                models={
                    self._asr_label: self._asr_rev,
                    PYANNOTE_COMMUNITY_REPO: f"pyannote-audio=={pyannote_ver}",
                },
                transcript_mode=mode_label,
                asr_setup_seconds=self._asr_setup_seconds,
                diarizer_setup_seconds=self._diarizer_setup_seconds,
                asr_out=asr_out,
                diarization_seconds=diar_seconds,
                selected_turns=selected_turns,
                extra_meta={
                    "pyannote_mode": self.pyannote_mode,
                    "pyannote_device_used": diar_out["device_used"],
                },
            )

        diar_res = run_senko_diarization(self._diarizer, audio, segments_mode=self.senko_segments)
        return _build_aligned_result(
            models={self._asr_label: self._asr_rev, "senko": diar_res["senko_version"]},
            transcript_mode=mode_label,
            asr_setup_seconds=self._asr_setup_seconds,
            diarizer_setup_seconds=self._diarizer_setup_seconds,
            asr_out=asr_out,
            diarization_seconds=diar_res["diarization_seconds"],
            selected_turns=diar_res["selected_turns"],
            extra_meta={
                "senko_device_used": self._diarizer_device_used,
                "senko_segments_mode": self.senko_segments,
                "senko_mer_cos": self.senko_mer_cos,
            },
        )

    def close(self) -> None:
        """Release model references and clear accelerator memory caches."""
        self._asr_model = None
        self._asr_processor = None
        self._diarizer = None
        self._loaded = False
        gc.collect()
        if "mlx.core" in sys.modules:
            clear_mlx_cache()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def parameter_devices(model: Any) -> list[str] | None:
    """Distinct devices holding an ASR model's parameters, or None when they cannot be read."""
    try:
        return sorted({str(parameter.device) for parameter in model.parameters()})
    except (AttributeError, TypeError):
        return None


def find_cuda_device_fallbacks(device_report: dict[str, Any]) -> list[str]:
    """Reasons a CUDA backend is not running where its name claims; empty means it stays on the GPU."""
    problems: list[str] = []
    devices = device_report.get("asr_parameter_devices")
    if not devices:
        problems.append("ASR parameter devices could not be read")
    else:
        offloaded = sorted(d for d in devices if not str(d).startswith("cuda"))
        if offloaded:
            problems.append(f"ASR weights are offloaded to {offloaded}")
    requested = device_report.get("senko_device_requested")
    used = device_report.get("senko_device_used")
    actual = device_report.get("senko_device_actual")
    # Where Senko really runs decides, whatever was requested or reported: a CUDA backend needs it on CUDA.
    if actual is None:
        problems.append("Senko device could not be read")
    elif not re.fullmatch(r"cuda(?::[0-9]+)?", str(actual)):
        problems.append(f"Senko runs on {actual!r} (requested {requested!r}, used {used!r}), not on CUDA")
    return problems


def _reset_cuda_peak_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def _read_cuda_peak_vram() -> tuple[int | None, str | None]:
    """Return (peak VRAM bytes, source) for the default CUDA device, or (None, None) when unavailable."""
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated()), "torch_max_memory_allocated"
    except ImportError:
        pass
    snap = _query_nvidia_smi_snapshot()
    if snap:
        return int(snap["memory_used_bytes"]), "nvidia_smi_snapshot"
    return None, None


def measured_prediction(
    result: dict[str, Any], *, backend: str, audio_name: str, duration: float, run_index: int
) -> dict[str, Any]:
    """One measured run in the scripts/benchmark.py JSON shape, so scripts/score.py accepts it."""
    return {
        **result,
        "backend": backend,
        "audio": audio_name,
        "audio_seconds": round(duration, 4),
        "rtf": float(result["processing_seconds"]) / duration,
        "measured_run": run_index,
    }


# The six groups of the Colab L4 notebook: both CUDA backends on the three short slices, Nano first.
BENCHMARK_GROUPS: tuple[tuple[str, str], ...] = (
    ("cohere-nano-cuda-senko", "smoke_45s"),
    ("cohere-2b-cuda-senko", "smoke_45s"),
    ("cohere-nano-cuda-senko", "short_4m"),
    ("cohere-2b-cuda-senko", "short_4m"),
    ("cohere-nano-cuda-senko", "overlap_3m"),
    ("cohere-2b-cuda-senko", "overlap_3m"),
)
MEASURED_RUNS = (1, 2, 3)


def group_name(backend: str, slice_name: str) -> str:
    """Result directory name of one group."""
    return f"{backend.removeprefix('cohere-')}_{slice_name}"


def group_spec(name: str) -> tuple[str, str] | None:
    """The (backend, slice) behind a result directory name, or None for any other name."""
    for backend, slice_name in BENCHMARK_GROUPS:
        if group_name(backend, slice_name) == name:
            return backend, slice_name
    return None


def group_status(group_dir: Path, *, backend: str, audio: str) -> tuple[str, list[str]]:
    """Judge a result directory: "absent", "complete", or "broken" with the reasons.

    Complete means summary.json parses and names this backend and audio, the measured runs are exactly
    1, 2 and 3, and every run's summary.run<N>.json exists and carries the same audio, backend and run.
    """
    leftovers = sorted(path.name for path in group_dir.glob("summary*.json")) if group_dir.is_dir() else []
    try:
        summary = json.loads((group_dir / "summary.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        if leftovers:
            return "broken", [f"{name} exists without summary.json" for name in leftovers]
        return "absent", []
    except (OSError, ValueError) as exc:
        return "broken", [f"summary.json cannot be read ({type(exc).__name__})"]
    if not isinstance(summary, dict):
        return "broken", ["summary.json is not a JSON object"]

    problems: list[str] = []
    for key, expected in (("backend", backend), ("audio", audio)):
        if summary.get(key) != expected:
            problems.append(f"summary.json names {key} {summary.get(key)!r}, expected {expected!r}")
    timing = summary.get("warm_inference")
    runs = timing.get("per_run") if isinstance(timing, dict) else None
    if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs):
        return "broken", [*problems, "summary.json has no warm_inference.per_run list"]
    numbers = [run.get("run") for run in runs]
    if any(not isinstance(number, int) or isinstance(number, bool) for number in numbers):
        return "broken", [*problems, "measured runs are not numbered with integers"]
    if sorted(numbers) != list(MEASURED_RUNS):
        return "broken", [*problems, f"measured runs are {numbers}, expected {list(MEASURED_RUNS)}"]

    for run in runs:
        name = f"summary.run{run['run']}.json"
        if run.get("prediction_file") != name:
            problems.append(f"run {run['run']} names prediction file {run.get('prediction_file')!r}, expected {name!r}")
            continue
        try:
            prediction = json.loads((group_dir / name).read_text(encoding="utf-8"))
        except FileNotFoundError:
            problems.append(f"{name} is missing")
            continue
        except (OSError, ValueError) as exc:
            problems.append(f"{name} cannot be read ({type(exc).__name__})")
            continue
        if not isinstance(prediction, dict):
            problems.append(f"{name} is not a JSON object")
            continue
        for key, expected in (("audio", audio), ("backend", backend), ("measured_run", run["run"])):
            # JSON booleans and floats can compare equal to integer run IDs.
            value = prediction.get(key)
            if type(value) is not type(expected) or value != expected:
                problems.append(f"{name} has {key}={value!r}, expected {expected!r}")
    return ("broken", problems) if problems else ("complete", [])


def _score_against_gt(result: dict[str, Any], gt_path: Path | None) -> dict[str, Any] | None:
    if gt_path is None:
        return None
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
    ref_turns = load_turns_from_benchmark_json(gt_data)
    hyp_turns = load_turns_from_benchmark_json(result)
    hyp_diar = load_diarization_turns_from_benchmark_json(result)
    cer = compute_cer(_turns_to_full_text(ref_turns), _turns_to_full_text(hyp_turns))
    cpcer = compute_cpcer(ref_turns, hyp_turns)
    der_collar = compute_der(ref_turns, hyp_diar, collar=0.25)
    der_strict = compute_der(ref_turns, hyp_diar, collar=0.0)
    return {
        "gt_file": gt_path.name,
        "ref_speakers": len(der_collar["ref_speakers"]),
        "hyp_speakers": len(der_collar["hyp_speakers"]),
        "cer": cer["cer"],
        "cpcer": cpcer["cpcer"],
        "der_025s": der_collar["der"],
        "der_0s": der_strict["der"],
        "missed_rate": der_collar["missed_rate"],
        "false_alarm_rate": der_collar["false_alarm_rate"],
        "confusion_rate": der_collar["confusion_rate"],
    }


def _extract_hybrid_telemetry(result: dict[str, Any]) -> dict[str, Any] | None:
    if "fallback_ratio" not in result:
        return None
    return {
        "fallback_ratio": result.get("fallback_ratio"),
        "fallback_acceptance_rate": result.get("fallback_acceptance_rate"),
        "effective_fallback_ratio": result.get("effective_fallback_ratio"),
        "discarded_fallback_seconds": result.get("discarded_fallback_seconds"),
        "executed_fallback_windows_count": result.get("executed_fallback_windows_count"),
        "accepted_fallback_windows_count": result.get("accepted_fallback_windows_count"),
    }


def resolve_requests_per_level(concurrency_level: int, requests_per_level: int) -> int:
    """Ensure statistically meaningful sample count (default >= max(32, 4 * concurrency))."""
    if requests_per_level > 0:
        return requests_per_level
    return max(32, concurrency_level * 4)


def run_concurrency_sweep(
    audio: Path,
    audio_duration: float,
    concurrency_levels: list[int],
    *,
    modes: list[str],
    requests_per_level: int = 0,
    vllm_url: str = "http://127.0.0.1:8000",
    vllm_model: str = "cohere",
    diarizer: Any | None = None,
    senko_segments: str = "merged",
    gpu_hourly_cost: float | None = None,
    poll_interval: float = 0.5,
    gpu_query_fn: Callable[[], dict[str, float] | None] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run concurrency stress tests in 'asr-only' and/or 'end-to-end' modes.

    In 'end-to-end' mode, concurrent requests share a single serialized Senko diarization
    worker (protected by diar_lock) as a Single Worker Baseline and separately measure lock
    queue time (`diarization_queue_seconds`) vs actual diarization time (`diarization_seconds`).
    """
    if "end-to-end" in modes and diarizer is None:
        raise RuntimeError("end-to-end concurrency mode requires a loaded diarizer")
    for level in concurrency_levels:
        if level <= 0:
            raise ValueError(f"Concurrency level must be positive, got {level}")

    diar_lock = threading.Lock()
    results_by_mode: dict[str, list[dict[str, Any]]] = {}

    for mode in modes:
        is_e2e = mode == "end-to-end"
        mode_rows: list[dict[str, Any]] = []
        for level in concurrency_levels:
            total_requests = resolve_requests_per_level(level, requests_per_level)
            queue_waits: list[float] = []
            asr_lats: list[float] = []
            diar_queue_waits: list[float] = []
            diar_lats: list[float] = []
            align_lats: list[float] = []
            service_lats: list[float] = []
            total_lats: list[float] = []
            errors = 0
            error_samples: list[str] = []
            empty_words = 0
            empty_turns = 0

            def _execute_one(submitted_at: float) -> dict[str, Any]:
                started_at = perf_counter()
                q_wait = started_at - submitted_at
                asr_out = transcribe_cohere_vllm_http(
                    audio,
                    base_url=vllm_url,
                    model=vllm_model,
                    language="zh",
                )
                asr_sec = float(asr_out["asr_seconds"])
                diar_q_sec = 0.0
                diar_sec = 0.0
                align_sec = 0.0
                missing_words = not bool(asr_out.get("words"))
                missing_turns = False
                if is_e2e:
                    if diarizer is None:
                        raise RuntimeError("end-to-end concurrency mode requires a loaded diarizer")
                    t_wait_start = perf_counter()
                    with diar_lock:
                        diar_q_sec = perf_counter() - t_wait_start
                        t_diar_start = perf_counter()
                        diar_res = run_senko_diarization(
                            diarizer, audio, segments_mode=senko_segments
                        )
                        diar_sec = perf_counter() - t_diar_start
                    missing_turns = not bool(diar_res.get("selected_turns"))
                    t_align_start = perf_counter()
                    align_words_to_turns(asr_out["words"], diar_res["selected_turns"])
                    align_sec = perf_counter() - t_align_start
                finished_at = perf_counter()
                return {
                    "queue_wait": q_wait,
                    "asr": asr_sec,
                    "diar_queue": diar_q_sec,
                    "diar": diar_sec,
                    "align": align_sec,
                    "service": finished_at - started_at,
                    "total": finished_at - submitted_at,
                    "missing_words": missing_words,
                    "missing_turns": missing_turns,
                }

            monitor = GpuTelemetryMonitor(poll_interval=poll_interval, query_fn=gpu_query_fn)
            monitor.start()
            wall_start = perf_counter()
            with ThreadPoolExecutor(max_workers=level) as pool:
                futures = [pool.submit(_execute_one, perf_counter()) for _ in range(total_requests)]
                for fut in as_completed(futures):
                    try:
                        rec = fut.result()
                        queue_waits.append(rec["queue_wait"])
                        asr_lats.append(rec["asr"])
                        diar_queue_waits.append(rec["diar_queue"])
                        diar_lats.append(rec["diar"])
                        align_lats.append(rec["align"])
                        service_lats.append(rec["service"])
                        total_lats.append(rec["total"])
                        if rec["missing_words"]:
                            empty_words += 1
                        if rec["missing_turns"]:
                            empty_turns += 1
                    except Exception as exc:
                        errors += 1
                        if len(error_samples) < 5:
                            error_samples.append(f"{type(exc).__name__}: {exc}")
            wall_seconds = perf_counter() - wall_start
            gpu_tel = monitor.stop()

            if errors:
                print(
                    f"WARNING: {mode} concurrency={level} failed {errors}/{total_requests} "
                    f"requests; samples={error_samples}",
                    file=sys.stderr,
                )
            if empty_words or empty_turns:
                print(
                    f"WARNING: {mode} concurrency={level} saw empty outputs "
                    f"(empty_asr_words={empty_words}, empty_diar_turns={empty_turns})",
                    file=sys.stderr,
                )

            ok_count = len(total_lats)
            tc = compute_throughput_and_cost(
                total_audio_seconds=audio_duration * ok_count,
                wall_clock_seconds=wall_seconds,
                gpu_hourly_cost=gpu_hourly_cost,
            )
            mode_rows.append(
                {
                    "concurrency_mode": mode,
                    "mode_label": (
                        "End-to-End concurrency (Single Diarization Worker)"
                        if is_e2e
                        else "ASR-only concurrency"
                    ),
                    "diarization_workers": 1 if is_e2e else 0,
                    "diarization_serialized": is_e2e,
                    "concurrency": level,
                    "total_requests": total_requests,
                    "succeeded": ok_count,
                    "failed": errors,
                    "error_samples": error_samples,
                    "wall_clock_seconds": round(wall_seconds, 4),
                    "queue_wait_seconds": summarize_latencies(queue_waits),
                    "asr_seconds": summarize_latencies(asr_lats),
                    "diarization_queue_seconds": summarize_latencies(diar_queue_waits),
                    "diarization_seconds": summarize_latencies(diar_lats),
                    "alignment_seconds": summarize_latencies(align_lats),
                    "service_seconds": summarize_latencies(service_lats),
                    "total_seconds": summarize_latencies(total_lats),
                    "gpu_telemetry": gpu_tel,
                    **tc,
                }
            )
        results_by_mode[mode] = mode_rows
    return results_by_mode


def main() -> None:
    load_dotenv()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    known, _ = pre.parse_known_args()
    yaml_defaults = load_yaml_defaults(known.config)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--backend", choices=tuple(MODELS.keys()), required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transcript-mode", choices=("verbatim", "clean"), default="clean")
    parser.add_argument("--senko-segments", choices=("merged", "raw"), default="merged")
    parser.add_argument("--senko-mer-cos", type=float, default=DEFAULT_HYBRID_MER_COS)
    parser.add_argument("--senko-device", choices=("auto", "coreml", "cuda", "cpu"), default="auto")
    parser.add_argument("--pyannote-mode", choices=("exclusive", "standard"), default="exclusive")
    parser.add_argument("--pyannote-device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--vllm-model", type=str, default="cohere")
    parser.add_argument("--overlap-min-sec", type=float, default=DEFAULT_OVERLAP_MIN_SEC)
    parser.add_argument("--fallback-pad-sec", type=float, default=DEFAULT_FALLBACK_PAD_SEC)
    parser.add_argument("--fallback-merge-gap", type=float, default=DEFAULT_FALLBACK_MERGE_GAP)
    parser.add_argument("--min-window-overlap-sec", type=float, default=DEFAULT_MIN_WINDOW_OVERLAP_SEC)
    parser.add_argument("--max-window-seconds", type=float, default=DEFAULT_MAX_WINDOW_SECONDS)
    parser.add_argument("--max-fallback-ratio", type=float, default=DEFAULT_MAX_FALLBACK_RATIO)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measure-runs", type=int, default=3)
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Write every measured run next to --out as <out stem>.run<N>.json for scripts/score.py",
    )
    parser.add_argument("--concurrency", type=int, nargs="*", default=[])
    parser.add_argument(
        "--concurrency-mode",
        choices=("asr-only", "end-to-end", "both"),
        default="both",
    )
    parser.add_argument(
        "--requests-per-level",
        type=int,
        default=0,
        help="Total requests per concurrency level (0 = max(32, 4 * concurrency))",
    )
    parser.add_argument("--gpu-hourly-cost", type=float, default=None)
    parser.add_argument("--currency", type=str, default="TWD")
    parser.add_argument("--allow-online", action=argparse.BooleanOptionalAction, default=False)
    add_cohere_guard_args(parser)
    if yaml_defaults:
        try:
            validated_defaults = validate_yaml_defaults(parser, yaml_defaults)
        except ValueError as exc:
            parser.error(str(exc))
        parser.set_defaults(**validated_defaults)
    args = parser.parse_args()
    cohere_guard = resolve_cohere_guard(args, parser)

    if args.allow_online:
        os.environ.pop("HF_HUB_OFFLINE", None)
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"

    if any(c <= 0 for c in args.concurrency):
        parser.error("--concurrency levels must be positive integers")
    if args.requests_per_level < 0:
        parser.error("--requests-per-level must be >= 0")
    if args.concurrency and args.backend != "cohere-2b-vllm-senko":
        parser.error("--concurrency is only supported with --backend cohere-2b-vllm-senko")

    with wave.open(str(args.audio), "rb") as wf:
        if (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) != (16000, 1, 2):
            parser.error("Input must be a 16 kHz mono 16-bit PCM WAV")
        duration = wf.getnframes() / wf.getframerate()

    if duration <= 0:
        parser.error("Input WAV has no audio frames")
    if args.backend == "vibevoice" and duration > 59 * 60:
        parser.error("This MLX VibeVoice implementation truncates audio beyond 59 minutes")

    if args.gt is not None:
        # A GT built for another clip would still score; it would only be meaningless.
        gt_data = json.loads(args.gt.read_text(encoding="utf-8"))
        for problem in gt_pairing_problems(gt_data, audio_filename=args.audio.name, audio_seconds=duration):
            parser.error(f"{args.gt}: {problem}")

    runner = PersistentBenchmarkRunner(
        backend=args.backend,
        transcript_mode=args.transcript_mode,
        senko_segments=args.senko_segments,
        senko_mer_cos=args.senko_mer_cos,
        senko_device=args.senko_device,
        pyannote_mode=args.pyannote_mode,
        pyannote_device=args.pyannote_device,
        vllm_url=args.vllm_url,
        vllm_model=args.vllm_model,
        overlap_min_sec=args.overlap_min_sec,
        fallback_pad_sec=args.fallback_pad_sec,
        fallback_merge_gap=args.fallback_merge_gap,
        min_window_overlap_sec=args.min_window_overlap_sec,
        max_window_seconds=args.max_window_seconds,
        max_fallback_ratio=args.max_fallback_ratio,
        local_files_only=not args.allow_online,
        cohere_guard=cohere_guard,
    )

    try:
        # Stage 1: Cold load once
        cold_load_seconds = runner.load()

        if args.backend in {"cohere-2b-cuda-senko", "cohere-nano-cuda-senko"}:
            # device_map="auto" may offload weights to CPU; Senko may pick another device than requested.
            devices = runner.device_report()
            fallbacks = find_cuda_device_fallbacks(devices)
            if fallbacks:
                raise RuntimeError(
                    f"{args.backend} is not running on the GPU: {'; '.join(fallbacks)} "
                    f"(devices: {json.dumps(devices)})"
                )

        # Stage 2: Warmup runs (same loaded instance, excluded from warm latency)
        first_warmup_proc = None
        for idx in range(max(0, args.warmup_runs)):
            w_res = runner.run_once(args.audio, duration)
            if idx == 0:
                first_warmup_proc = round(float(w_res["processing_seconds"]), 4)

        # Stage 3: Warm measurement runs under continuous GPU telemetry monitoring
        _reset_cuda_peak_memory()
        warm_monitor = GpuTelemetryMonitor(poll_interval=0.5)
        warm_monitor.start()
        warm_results: list[dict[str, Any]] = []
        warm_e2e_list: list[float] = []
        warm_proc_list: list[float] = []
        for _ in range(max(1, args.measure_runs)):
            t0 = perf_counter()
            res = runner.run_once(args.audio, duration)
            e2e = perf_counter() - t0
            warm_results.append(res)
            warm_e2e_list.append(e2e)
            warm_proc_list.append(float(res["processing_seconds"]))
        warm_gpu_tel = warm_monitor.stop()
        cuda_peak_vram, vram_source = _read_cuda_peak_vram()
        telemetry_peak = warm_gpu_tel.get("vram_used_max_bytes")
        if args.backend == "cohere-2b-vllm-senko":
            # The vLLM server owns the weights; this client's torch allocator knows nothing about them.
            warm_peak_vram_bytes = telemetry_peak or cuda_peak_vram
            if telemetry_peak:
                vram_source = "nvidia_smi_telemetry_max"
        else:
            warm_peak_vram_bytes = cuda_peak_vram or telemetry_peak
            vram_source = vram_source or ("nvidia_smi_telemetry_max" if telemetry_peak else None)

        prediction_files: list[str | None] = [None] * len(warm_results)
        if args.save_predictions:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            for idx, res in enumerate(warm_results, start=1):
                name = f"{args.out.stem}.run{idx}.json"
                prediction = measured_prediction(
                    res,
                    backend=args.backend,
                    audio_name=args.audio.name,
                    duration=duration,
                    run_index=idx,
                )
                (args.out.parent / name).write_text(
                    json.dumps(prediction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                prediction_files[idx - 1] = name

        per_run = [
            {
                "run": idx,
                "processing_seconds": round(float(res["processing_seconds"]), 4),
                "end_to_end_seconds": round(e2e, 4),
                "rtf": round(float(res["processing_seconds"]) / duration, 4),
                "prediction_file": prediction_files[idx - 1],
            }
            for idx, (res, e2e) in enumerate(zip(warm_results, warm_e2e_list), start=1)
        ]

        rep = warm_results[-1]
        warm_mean_proc = mean(warm_proc_list)
        throughput_cost = compute_throughput_and_cost(
            total_audio_seconds=duration,
            wall_clock_seconds=warm_mean_proc,
            gpu_hourly_cost=args.gpu_hourly_cost,
        )

        # Stage 4: Optional concurrency sweep (asr-only / end-to-end)
        concurrency_sweep: dict[str, list[dict[str, Any]]] = {}
        if args.concurrency and args.backend == "cohere-2b-vllm-senko":
            sweep_modes = (
                ["asr-only", "end-to-end"]
                if args.concurrency_mode == "both"
                else [args.concurrency_mode]
            )
            concurrency_sweep = run_concurrency_sweep(
                args.audio,
                duration,
                args.concurrency,
                modes=sweep_modes,
                requests_per_level=args.requests_per_level,
                vllm_url=args.vllm_url,
                vllm_model=args.vllm_model,
                diarizer=runner.diarizer,
                senko_segments=args.senko_segments,
                gpu_hourly_cost=args.gpu_hourly_cost,
            )

        raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_ram_bytes = raw_rss * 1024 if sys.platform.startswith("linux") else raw_rss
        env_report = collect_env_report()
        effective_config = {
            "backend": args.backend,
            "transcript_mode": rep.get("transcript_mode", args.transcript_mode),
            "senko_segments": args.senko_segments,
            "senko_mer_cos": rep.get("senko_mer_cos", args.senko_mer_cos),
            "senko_device": args.senko_device,
            "pyannote_mode": args.pyannote_mode,
            "pyannote_device": args.pyannote_device,
            "vllm_model": args.vllm_model,
            "overlap_min_sec": args.overlap_min_sec,
            "fallback_pad_sec": args.fallback_pad_sec,
            "fallback_merge_gap": args.fallback_merge_gap,
            "min_window_overlap_sec": args.min_window_overlap_sec,
            "max_window_seconds": args.max_window_seconds,
            "max_fallback_ratio": args.max_fallback_ratio,
            "warmup_runs": args.warmup_runs,
            "measure_runs": args.measure_runs,
            "concurrency": args.concurrency,
            "concurrency_mode": args.concurrency_mode,
            "requests_per_level": args.requests_per_level,
            "allow_online": args.allow_online,
            "gpu_hourly_cost": args.gpu_hourly_cost,
            "currency": args.currency,
        }
        if cohere_guard is not None:
            effective_config.update(cohere_guard_effective_config(cohere_guard))
        device_label = (
            env_report.get("gpu_name")
            or ("cuda" if env_report.get("cuda_available") else None)
            or rep.get("senko_device_used")
            or rep.get("pyannote_device_used")
            or rep.get("overlap_device_used")
            or args.senko_device
        )

        accuracy = _score_against_gt(rep, args.gt)
        if accuracy is not None:
            accuracy["measured_run"] = len(warm_results)

        payload = {
            "backend": args.backend,
            "models": rep.get("models"),
            "persistent_model_reuse": args.backend != "hybrid-cohere-vibevoice",
            "environment": env_report,
            "devices": runner.device_report(),
            "audio": args.audio.name,
            "audio_seconds": round(duration, 4),
            "provenance": collect_provenance(
                repo_root=REPO_ROOT,
                audio_path=args.audio,
                effective_config=effective_config,
                model_revisions=rep.get("models"),
                device=device_label,
            ),
            "cold_start": {
                "model_load_seconds": round(cold_load_seconds, 4),
                "first_inference_processing_seconds": first_warmup_proc,
                "cold_total_seconds": (
                    round(cold_load_seconds + first_warmup_proc, 4)
                    if first_warmup_proc is not None
                    else round(cold_load_seconds, 4)
                ),
            },
            "warm_inference": {
                "runs": len(warm_results),
                "per_run": per_run,
                "processing_seconds": summarize_latencies(warm_proc_list),
                "end_to_end_seconds": summarize_latencies(warm_e2e_list),
                "rtf": round(warm_mean_proc / duration, 4),
                "gpu_telemetry": warm_gpu_tel,
                **throughput_cost,
                "currency": args.currency,
                "gpu_hourly_cost": args.gpu_hourly_cost,
            },
            "resources": {
                "peak_vram_bytes": warm_peak_vram_bytes,
                "peak_vram_source": vram_source,
                "peak_ram_bytes": peak_ram_bytes,
                "gpu_telemetry": warm_gpu_tel,
            },
            "accuracy": accuracy,
            "hybrid": _extract_hybrid_telemetry(rep),
            "concurrency_sweep": concurrency_sweep,
        }
        if rep.get("cohere_guard") is not None:
            payload["cohere_guard"] = rep["cohere_guard"]
    finally:
        runner.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote GPU benchmark summary -> {args.out}")
    for name in prediction_files:
        if name:
            print(f"Wrote measured run prediction -> {args.out.parent / name}")


if __name__ == "__main__":
    main()
