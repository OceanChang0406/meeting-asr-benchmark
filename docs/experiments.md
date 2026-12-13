# Experimental Design & CUDA Concurrency Protocol (Milestone 4)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## 1. Separating Cold Model Load from Warm Inference

`scripts/gpu_benchmark.py` isolates initialization from steady-state serving throughput:
1. **Stage 1 (`load()`)**: loads ASR and diarizer models once and records `cold_start.model_load_seconds`.
2. **Stage 2 (`warmup_runs`)**: executes warmup inference passes (recording `first_inference_processing_seconds`) to exclude CUDA JIT/allocator warmup from measured runs.
3. **Stage 3 (`measure_runs`)**: resets CUDA peak memory stats, starts `GpuTelemetryMonitor` (`nvidia-smi` polling), and measures warm latency statistics (`min/mean/p50/p95/p99/max`), `rtf`, and peak VRAM.

## 2. ASR-Only vs. Serialized End-to-End Concurrency Baseline

`run_concurrency_sweep()` distinguishes server ASR scaling from whole-pipeline scheduling:
- **`asr-only`**: concurrent clients post WAV uploads directly to vLLM's OpenAI `/v1/audio/transcriptions` endpoint (`diarization_workers=0`, `diarization_serialized=False`).
- **`end-to-end` (Single Diarization Worker Baseline)**: concurrent clients execute vLLM HTTP ASR in parallel, then acquire a shared `diar_lock` around Senko diarization (`diarization_workers=1`, `diarization_serialized=True`), separately reporting `queue_wait_seconds`, `asr_seconds`, `diarization_queue_seconds`, `diarization_seconds`, `alignment_seconds`, `service_seconds`, and `total_seconds`.

## 3. Fail-Fast Hardware & Provenance Guards

- **GPU Gate (`--require-cuda`)**: `deploy/cuda/check_env.py --require-cuda` is invoked before downloading datasets or models in Colab L4 Step 2 and by default (`REQUIRE_CUDA=1`) in `deploy/cuda/run_gputw_benchmark.sh`, ensuring diagnostic JSON (`env_check.json`) is saved even when halting on missing CUDA.
- **Provenance Separation**: Runtime weights revisions (`model_revisions`, e.g. Transformers `_commit_hash` or `null` when hidden behind HTTP APIs) are stored separately from the software `backend` identifier, paired with `audio_sha256`, normalized `effective_config`, `config_sha256`, and verified repo commit / `.bundle_version.json` metadata.
