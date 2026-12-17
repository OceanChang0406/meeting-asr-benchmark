# Architecture Design (Milestone 4: Cross-Platform + CUDA Deployment)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## System Architecture

The repository cleanly separates speech recognition adapters, diarization engines, word-to-turn alignment, experimental overlap routing, evaluation metrics, provenance capture, and CUDA/GPUTW orchestration.

```text
src/
├── asr/          # cohere_patch.py, cohere_mlx.py, cohere_guard.py, vibevoice_mlx.py, cohere_vllm.py
├── diarization/  # senko_runner.py, pyannote_runner.py
├── alignment/    # aligner.py
├── routing/      # overlap_detector.py, hybrid_router.py
├── pipeline/     # fast.py, hybrid.py
└── eval/         # metrics.py, attribution.py, aishell4.py, provenance.py
deploy/cuda/      # Dockerfile, README.md, check_env.py, write_provenance.py, colab_l4_benchmark.ipynb, start_vllm_cohere.sh, run_gputw_benchmark.sh
scripts/          # benchmark.py, attribute_errors.py, gpu_benchmark.py, export_deploy_bundle.py, prepare_aishell4.py, build_gt_reviewer.py, score.py
```

## Milestone 4 Additions

- **`deploy/cuda/check_env.py`**: Inspects Torch CUDA availability, compute capability (including `sm_120` Blackwell compatibility checks), VRAM, `nvidia-smi`, package versions, and `HF_HOME` readiness. Supports `--require-cuda` and `--require-gpu NAME` (GPU model) to fail fast while always writing diagnostic JSON first, which also records the Python version and the commit of git-installed packages.
- **`deploy/cuda/Dockerfile` & `.dockerignore`**: Builds Python 3.12 + `[cuda]` runtime image via `uv sync --frozen --extra cuda --no-dev` plus PEP 508 `senko[nvidia] @ git+...`. `.dockerignore` uses a default-deny (`*`) allowlist matching audited public files plus `.env.example`, `manifest.json`, and optional `.bundle_version.json` / `GIT_COMMIT` provenance.
- **`scripts/export_deploy_bundle.py`**: Intersects Git-tracked paths (`git ls-files -z`) with an audited public allowlist, rejects symlinks (including symlinked parent directories), strips `uid/gid/uname/gname` from tar headers, and embeds `.bundle_version.json` (`git_commit`, `git_dirty`, `exported_at_utc`). Fails closed outside Git repositories.
- **`src/asr/cohere_vllm.py`**: Hosts the Transformers CUDA (`Cohere 2B` / `Nano`) and OpenAI-compatible vLLM HTTP adapters. Automatically micro-batches long inputs (`DEFAULT_CUDA_CHUNK_BATCH_SIZE = 16`) to avoid cuDNN 32-bit `F.conv2d` index overflows on hour-long audio while cutting peak VRAM, resolves 40-character Hugging Face cache snapshot commits via `snapshot_download(..., local_files_only=True)` when `model.config._commit_hash` is `None`, and supports opt-in `--cohere-guard` sample-exact half re-runs.
- **`scripts/gpu_benchmark.py`**:
  - `PersistentBenchmarkRunner`: loads model + diarizer once (`cold_start`), executes `--warmup-runs`, then reuses resident instances across `--measure-runs`, forwarding `--cohere-guard` when enabled. For the `cohere-*-cuda-senko` backends it stops right after loading when the ASR weights or Senko are not on CUDA. `--save-predictions` writes every measured run in the format `scripts/score.py` accepts.
  - `group_status()`: judges a result directory `absent`, `complete` or `broken` (parseable summary naming its backend and audio, runs 1, 2 and 3 once each, a matching prediction file for each). The Colab notebook's Step 4 skips only complete groups and Step 5 scores only those.
  - `run_concurrency_sweep()`: benchmarks `asr-only` (`diarization_workers=0`) vs `end-to-end` (`diarization_workers=1`, `diarization_serialized=True`) using HTTP requests to a local/remote vLLM server, reporting 7 per-stage timing distributions (`min/mean/p50/p95/p99/max`), `error_samples`, and throughput/cost per audio hour.
  - `GpuTelemetryMonitor`: polls `nvidia-smi` at configurable intervals for `gpu_util_*` and `vram_used_*`.
- **`src/eval/provenance.py`**: Resolves Git commit/dirty status only when `git rev-parse --show-toplevel == repo_root` (falling back to `.bundle_version.json` when extracted inside another directory), computes `audio_sha256` and `config_sha256`, and records package versions and device hints without leaking environment secrets.
