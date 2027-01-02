# Benchmark architecture

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

Use `scripts/benchmark.py` for a single prediction. The fast path assigns recognized words to diarization turns. Hybrid loads its own models and selectively replaces windows. Native MLX bypasses that alignment step. Qwen supplies text only and MOSS supplies speaker turns.

`scripts/gpu_benchmark.py` reuses loaded models across warm runs except for Hybrid (`persistent_model_reuse=false`). Use this runner for CUDA device checks, bundle validation and chunk batching controls. Its group summary is for timing and resource analysis. Pass saved individual predictions to `scripts/score.py`. Predictions share the fields needed for scoring. Do not assume they include every raw diarization or provenance field of the single-run format. Preserve the group summary alongside them. Run configurations in separate processes because cache settings and alignment diagnostics are process-wide. Check free device memory for Senko before sharing a GPU with vLLM.

`scripts/transcribe_meeting.py` imports local audio for offline transcription or replays saved turns. `src/app` keeps raw, OpenCC s2tw display and edited text separate. The 127.0.0.1 reviewer lets users correct speaker labels and export TXT, Markdown, SRT and JSON. Canonical WAV import bypasses ffmpeg. Overwrite transactions back up existing files with hard links or copies and publish the session last.

Offline fusion and edit attribution use dynamic programming. Memory can grow with the product of the input lengths. Check on shorter inputs before attempting multi-hour comparisons.

## System Architecture

The repository cleanly separates speech recognition adapters, diarization engines, word-to-turn alignment, experimental overlap routing, evaluation metrics, provenance capture, and CUDA/GPUTW orchestration.

```text
src/
├── app/          # display.py, ingest.py, server.py, session.py
├── asr/          # cohere_patch.py, cohere_mlx.py, cohere_guard.py, vibevoice_mlx.py, cohere_vllm.py, native_mlx.py
├── diarization/  # senko_runner.py, pyannote_runner.py
├── alignment/    # aligner.py
├── routing/      # overlap_detector.py, hybrid_router.py
├── pipeline/     # fast.py, hybrid.py
└── eval/         # metrics.py, attribution.py, baseline_audit.py, fusion.py, aishell4.py, provenance.py
deploy/cuda/      # Dockerfile, README.md, check_env.py, write_provenance.py, colab_l4_benchmark.ipynb, start_vllm_cohere.sh, run_gputw_benchmark.sh
scripts/          # benchmark.py, attribute_errors.py, audit_m4_baseline.py, gpu_benchmark.py, export_deploy_bundle.py, prepare_aishell4.py, build_gt_reviewer.py, score.py, transcribe_meeting.py
```

## Milestone 4 Additions

- **`deploy/cuda/check_env.py`**: Inspects Torch CUDA availability, compute capability (including `sm_120` Blackwell compatibility checks), VRAM, `nvidia-smi`, package versions, and `HF_HOME` readiness. Supports `--require-cuda` and `--require-gpu NAME` (GPU model) to fail fast while always writing diagnostic JSON first, which also records the Python version and the commit of git-installed packages.
- **[`scripts/audit_m4_baseline.py`](experiments.md#offline-m4-baseline-audit)** uses `src/eval/baseline_audit.py` to check manifest hashes, pair Guard predictions and diagnose speaker attribution. It calls `scripts/score.py` for new scores and keeps the input predictions and adjacent scores intact.
- **`deploy/cuda/Dockerfile` & `.dockerignore`**: Builds a Python 3.12 runtime on CUDA 13.2.0 (Ubuntu 24.04) with `build-essential` and `uv sync --frozen --extra cuda --no-dev`. Git installs of Transformers and `senko @ git+...` use constraints for Torch 2.15.0 and `huggingface-hub` 2.7.0. When generating container provenance, `write_provenance.py` records `bundle_content_sha256` and `bundle_file_count`. `.dockerignore` uses a default-deny (`*`) allowlist matching audited public files plus `.env.example`, `manifest.json`, and optional `.bundle_version.json` / `GIT_COMMIT` provenance.
- **`scripts/export_deploy_bundle.py`**: Intersects Git-tracked paths (`git ls-files -z`) with an audited public allowlist shared with `src/eval/provenance.py`, rejects symlinks below the repository root (including symlinked parent directories within the repository), strips `uid/gid/uname/gname` from tar headers, and embeds `.bundle_version.json` (`git_commit`, `git_dirty`, `bundle_content_sha256`, `bundle_file_count`, `exported_at_utc`). Fails closed outside Git repositories.
- [Native MLX](experiments.md#native-mlx) runs one local model per isolated Python worker. The benchmark validates the result before writing JSON. Qwen text has no speaker or timestamp metrics.
- **`src/asr/cohere_vllm.py`**: Hosts the Transformers CUDA (`Cohere 2B` / `Nano`) and OpenAI-compatible vLLM HTTP adapters. Automatically micro-batches long inputs (`DEFAULT_CUDA_CHUNK_BATCH_SIZE = 16`, configurable via `--max-chunks-per-batch`) to avoid cuDNN 32-bit `F.conv2d` index overflows on hour-long audio while cutting peak VRAM, resolves 40-character Hugging Face cache snapshot commits via `snapshot_download(..., local_files_only=True)` when `model.config._commit_hash` is `None`, and supports opt-in `--cohere-guard` sample-exact half re-runs with strict timestamp preservation so invalid rerun timestamps are rejected instead of clamped.
- **`scripts/gpu_benchmark.py`**:
  - `PersistentBenchmarkRunner`: loads model + diarizer once (`cold_start`), executes `--warmup-runs`, then reuses resident instances across `--measure-runs`, forwarding `--cohere-guard` and `--max-chunks-per-batch` when configured. For the `cohere-*-cuda-senko` backends it stops right after loading when the ASR weights or Senko are not on CUDA, and verifies unpacked bundle content integrity before loading models. `--save-predictions` writes every measured run in the format `scripts/score.py` accepts, and `warm_inference.cohere_guard_seconds` averages `guard_total` across measured runs only (not additive to `asr_seconds`).
  - `group_status()`: judges a result directory `absent`, `complete` or `broken` (parseable summary naming its backend and audio, CUDA device checks, valid/matching `provenance.audio_sha256` and `provenance.config_sha256` recomputed from `provenance.effective_config` and compared against the expected config fingerprint from `expected_config_for_argv()`, optional code version pins, runs 1, 2 and 3 once each, and scorable prediction JSONs validating `text`, `turns`, and `segments` objects and requiring scorable speech turns/segments whenever `text` contains non-tag speech while allowing legitimate silence and non-speech markers). The Colab notebook's Step 4 skips only complete groups and Step 5 checks every group plus re-verifies completed slices against `manifest.json` via `scripts/prepare_aishell4.py:verify_slices()` before scoring or packing anything.
  - `run_concurrency_sweep()`: benchmarks `asr-only` (`diarization_workers=0`) vs `end-to-end` (`diarization_workers=1`, `diarization_serialized=True`) using HTTP requests to a local/remote vLLM server, reporting 7 per-stage timing distributions (`min/mean/p50/p95/p99/max`), `error_samples`, and throughput/cost per audio hour.
  - `GpuTelemetryMonitor`: polls `nvidia-smi` at configurable intervals for `gpu_util_*` and `vram_used_*`.
- **`src/eval/provenance.py`**: Resolves Git commit/dirty status only when `git rev-parse --show-toplevel == repo_root` (falling back to `.bundle_version.json` when extracted inside another directory), computes and verifies deterministic `bundle_content_sha256` across allowlisted files, computes `audio_sha256` and `config_sha256`, and records package versions and device hints without leaking environment secrets.

The [offline fusion function](experiments.md#offline-consensus-fusion) operates on saved text. It does not invoke recognition, rescore audio or change speaker assignments.
