# Meeting ASR Benchmark

[English](./README.md) | [繁體中文](./README.zh-TW.md)

A reproducible multi-speaker Automatic Speech Recognition (ASR) and Speaker Diarization benchmarking suite built for **Apple Silicon (MLX + CoreML)** and **NVIDIA CUDA / vLLM**, featuring CJK UTF-8 word alignment fixes, standardized `CER` / `cpCER` / interval-intersection `DER` scoring, an experimental overlap-triggered hybrid router, an opt-in repetition guard for MLX and CUDA Cohere backends, automatic CUDA chunk micro-batching (`16` chunks/batch) for hour-long recordings, and a public `AISHELL-4` benchmark pipeline.

---

## Architecture Overview

```mermaid
flowchart TD
    A["16 kHz Mono PCM WAV Input"] --> B["Fast Path ASR\n(Cohere Transcribe 2 MLX / CUDA Transformers / vLLM HTTP)"]
    A --> C["Fast Path Diarizer\n(Senko CoreML/CUDA/CPU or pyannote)"]
    B --> D["Alignment Engine (src/alignment/aligner.py)\nMax-Overlap + Pause Snap + Micro-Island Smoothing"]
    C --> D
    D --> E{"Hybrid Mode (Experimental M4)\nOverlap Detection (pyannote)"}
    E -- "Low Overlap / Within Fast Path" --> F["Fast Path Speaker Transcript"]
    E -- "Within Budget + Safeguards" --> G["VibeVoice-ASR 4-bit MLX -> CAM++ Mapping"]
    G --> H["Hybrid Speaker Transcript + Adoption Telemetry"]
    F --> I["scripts/score.py"]
    H --> I
    A --> M["MOSS MLX"] --> I
    A --> Q["Qwen3-ASR MLX · CER only"] --> I
```
The Cohere repetition guard is opt-in. Benchmark runners record provenance. Scoring consumes prediction files.

---

## Capabilities & Verification Status

> **Hardware coverage** — 15 measured runs across five AISHELL-4 slices on Apple M4, plus live **NVIDIA L4 (Colab)** validation across all 5 AISHELL-4 slices (unguarded baseline + `--cohere-guard` + `micro-batch 16` through `60 m`). Live `vLLM` / RTX 3090 concurrency and RTX 5090 still await hardware execution.

| Backend | Components | Implementation & Tests | Hardware Status |
|---|---|---|---|
| `moss-0.9b-mlx-8bit` | MOSS 0.9B | [Speaker turns](docs/experiments.md#native-mlx) | M4 45 s smoke + 5 saved outputs |
| `qwen3-asr-1.7b-mlx` | Qwen3-ASR 1.7B | [Text-only CER](docs/experiments.md#native-mlx) | M4 45 s smoke + 5 saved outputs |
| `vibevoice` | `mlx-community/VibeVoice-ASR-4bit` | Implemented & unit-tested *(59-min MLX limit)* | Measured on M4 (2 slices) |
| `cohere-nano-senko` | Cohere 2 Nano 6-bit MLX + Senko | Implemented & unit-tested | Measured on M4 (4 slices) |
| `cohere-2b-senko` | Cohere 2B 6-bit MLX + Senko | Implemented & unit-tested | Measured on M4 (5 slices) |
| `cohere-2b-pyannote` | Cohere 2B 6-bit MLX + pyannote | Implemented & unit-tested *(gated HF login)* | Measured on M4 (2 slices) |
| `hybrid-cohere-vibevoice` | `cohere-2b-senko` + pyannote + VibeVoice + CAM++ | **Experimental** *(hallucination & adoption guards)* | Measured on M4 (2 slices) |
| `cohere-2b-cuda-senko` | `CohereLabs/cohere-transcribe-2.0` + Senko | Implemented & unit-tested *(guard + micro-batch 16 + SHA fallback)* | **Measured on NVIDIA L4 (5 slices)** |
| `cohere-nano-cuda-senko` | `CohereLabs/cohere-transcribe-2.0-nano` + Senko | Implemented & unit-tested *(guard + micro-batch 16 + SHA fallback)* | **Measured on NVIDIA L4 (5 slices)** |
| `cohere-2b-vllm-senko` | vLLM OpenAI HTTP + Senko | Client, launcher & concurrency mock-tested | **Awaiting GPU / vLLM Server** |

---

## Repository Layout

```text
ASR/
├── .env.example                    # Template for Hugging Face cache paths (never commit .env)
├── .dockerignore                   # Default-deny (*) allowlist matching audited public files & .bundle_version.json
├── pyproject.toml                  # Python 3.12 dependencies (Darwin markers + optional [cuda] extra)
├── uv.lock
├── CONTRIBUTING.md
├── LICENSE                         # Apache-2.0
├── THIRD_PARTY_NOTICES.md          # Third-party licenses and attributions
├── README.md / README.zh-TW.md
├── docs/                           # architecture.md, benchmarks.md, experiments.md, roadmap.md
├── configs/
│   ├── m4_default.yaml             # Apple M4 default runtime config (overridable via CLI)
│   └── cuda_default.yaml           # NVIDIA CUDA / vLLM default config (verified on Colab L4 for CUDA backends)
├── data/
│   └── public/aishell4/
│       └── manifest.json           # 5 public AISHELL-4 test slices & SHA-256 checksums
├── deploy/cuda/                    # Dockerfile, check_env.py (--require-cuda), Colab L4 notebook, GPUTW & vLLM scripts
├── src/
│   ├── app/                        # Audio import, display, review and export
│   ├── asr/                        # cohere_patch.py, cohere_mlx.py, cohere_guard.py, vibevoice_mlx.py, cohere_vllm.py, native_mlx.py
│   ├── diarization/                # senko_runner.py, pyannote_runner.py
│   ├── alignment/                  # aligner.py
│   ├── routing/                    # overlap_detector.py, hybrid_router.py
│   ├── pipeline/                   # fast.py, hybrid.py
│   └── eval/                       # metrics.py, attribution.py, baseline_audit.py, fusion.py, aishell4.py, provenance.py
├── scripts/
│   ├── transcribe_meeting.py       # Local meeting transcript CLI
│   ├── benchmark.py                # Unified Apple M4 / CUDA / vLLM CLI + YAML overrides
│   ├── attribute_errors.py          # Edit-path error attribution per time region (diagnostic, counts only)
│   ├── audit_m4_baseline.py        # Offline rescoring, Guard comparisons and speaker diagnostics
│   ├── gpu_benchmark.py            # Persistent cold/warm GPU harness, concurrency telemetry & provenance
│   ├── export_deploy_bundle.py     # Tracked-intersection clean tarball exporter (strips UID/GID & symlinks)
│   ├── prepare_aishell4.py         # Reproducible AISHELL-4 downloader & slicer
│   ├── build_gt_reviewer.py        # Standalone HTML audio review & Ground Truth exporter
│   └── score.py                    # CER / cpCER / interval-intersection DER scorer
└── tests/                          # 305 offline unit & mock tests across 13 modules
```

---

## Quick Start

### 1. Hardware & Software Prerequisites
- **Toolchain**: Python `>=3.12,<3.13` and `uv`.
- **Apple Silicon M4**: macOS `arm64` (`uv sync`).
- **Linux / NVIDIA CUDA**: `uv sync --extra cuda --no-dev` plus Hugging Face `transformers` main branch and `senko` (see [`deploy/cuda/README.md`](./deploy/cuda/README.md)); live GPU execution requires NVIDIA CUDA drivers and network access for model downloads.
- **Audio & Cache**: Benchmark inputs must be `16 kHz` mono `16-bit PCM WAV`. Offline cache mode (`HF_HUB_OFFLINE=1`) is enforced by default; pass `--allow-online` on first model download, and `hf auth login` for gated `pyannote/speaker-diarization-community-1`. Copy `.env.example` to `.env` if customizing `HF_HOME`.
- Both shipped presets default to offline model caches. Custom YAML can override the default. Explicit CLI flags take precedence. The Colab example passes `--allow-online`.

### 2. Run All Offline Unit Tests (No Private Data, GPU, or Model Downloads Required)

```bash
uv sync --frozen
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

Expected: **305 tests** pass (`OK`). Without ffmpeg, two decoder tests skip. All CLI/pipeline modules import cleanly on Linux without importing `mlx`.

Already have M4 prediction JSON files? The [offline baseline audit](docs/experiments.md#offline-m4-baseline-audit) rescores them, compares Guard runs and checks attribution for speakers with little total speech using only the CPU.

Compare three saved drafts with [offline consensus fusion](docs/experiments.md#offline-consensus-fusion). The [aggregate comparison](docs/benchmarks.md#three-draft-fusion) includes regressions.

For saved meeting drafts, start with [speaker diagnostics](docs/benchmarks.md#speaker-comparison) and compare fusion against the original. [Second-pass judging](docs/benchmarks.md#second-pass-results) and [TinyASR prompting](docs/benchmarks.md#tinyasr-on-apple-m4) remain research results.

### Local meeting review

Replay a saved benchmark JSON with turns using `scripts/transcribe_meeting.py`. Mono 16 kHz PCM16 WAV needs no decoder. Other WAV files, M4A and MP3 require ffmpeg. OpenCC s2tw creates a Traditional Chinese display layer while preserving the original. Open the printed 127.0.0.1 URL and save edits before exporting TXT, Markdown, SRT and JSON. Keep recordings and sessions outside the repository.

```bash
work="$HOME/meeting-review"
.venv/bin/python scripts/transcribe_meeting.py run "$work/input.wav" --from-benchmark-json "$work/prediction.json" --out-dir "$work/session"
.venv/bin/python scripts/transcribe_meeting.py review "$work/session/session.json"
# After saving, stop the server with Ctrl+C before exporting.
.venv/bin/python scripts/transcribe_meeting.py export "$work/session/session.json" --out-dir "$work/exports"
```

### 3. Reproduce Public `AISHELL-4` Pipeline & Check Environment

```bash
# Verify GPU/CPU environment (add --require-cuda on GPU nodes before downloading assets,
# or --require-cuda --require-gpu "NVIDIA L4" on Colab so another GPU model also stops the run)
.venv/bin/python deploy/cuda/check_env.py --out /tmp/env_check.json

# Download and slice public AISHELL-4 benchmarks (requires internet)
.venv/bin/python scripts/prepare_aishell4.py --allow-online

# Run Apple M4 Fast Mode on smoke_45s and score against Ground Truth
.venv/bin/python scripts/benchmark.py --config configs/m4_default.yaml \
  cohere-2b-senko data/public/aishell4/audio/smoke_45s.wav /tmp/smoke_45s_pred.json \
  --allow-online --overwrite
.venv/bin/python scripts/score.py data/public/aishell4/gt/smoke_45s_gt.json /tmp/smoke_45s_pred.json

# Optional: opt-in repetition guard for MLX & CUDA Cohere backends (adds a "cohere_guard" report)
.venv/bin/python scripts/benchmark.py --config configs/m4_default.yaml \
  cohere-2b-senko data/public/aishell4/audio/overlap_3m.wav /tmp/overlap_3m_guard.json \
  --allow-online --overwrite --cohere-guard

# Build a clean deployment bundle (.tar.gz) for Colab L4 / remote GPU
.venv/bin/python scripts/export_deploy_bundle.py --out /tmp/asr_deploy_bundle.tar.gz
```

See [`deploy/cuda/README.md`](./deploy/cuda/README.md) for Colab L4 Notebook, `start_vllm_cohere.sh`, and `run_gputw_benchmark.sh` instructions.

---

## Public Results & Limitations (`AISHELL-4`)

On the 25-minute meeting, **2B reduced character error by 5.15 percentage points** compared with Nano and took about twice as long. Both returned six speaker labels against seven in the reference.

Apple M4 (32 GB), Cohere 6-bit + Senko. One run per configuration. Processing excludes setup. Lower error rates are better.

| Slice | Model | Process s | Speakers ref/out | CER | cpCER | DER ±0.25 s |
|---|---|---:|---:|---:|---:|---:|
| `smoke_45s` | 2B | 1.54 | 7/1 | 29.03% | 48.39% | 5.56% |
| `short_4m` | 2B | 8.11 | 7/3 | 14.98% | 17.31% | 2.95% |
| `short_4m` | Nano | 3.34 | 7/3 | 19.94% | 21.15% | 3.15% |
| `overlap_3m` | 2B | 6.60 | 5/3 | 32.28% | 38.31% | 21.60% |
| `overlap_3m` | Nano | 2.99 | 5/3 | 30.61% | 35.06% | 21.37% |
| `medium_25m` | 2B | 53.17 | 7/6 | 20.74% | 28.52% | 8.77% |
| `medium_25m` | Nano | 25.87 | 7/6 | 25.89% | 32.77% | 8.59% |
| `long_60m_synthetic` | 2B | 135.04 | 12/10 | 23.91% | 43.35% | 16.98% |
| `long_60m_synthetic` | Nano | 61.31 | 12/10 | 23.05% | 41.87% | 16.99% |

The 60-minute input joins two meetings for stress testing only. Several slices share source audio, so avoid pooling their accuracy scores.

**NVIDIA L4 baseline without the repetition guard (P-003B)**

Both models used Senko. Each row shows mean processing time after one warmup per model. All three measured runs per model gave the same scores. The M4 table uses single runs with different model precision and software. The [measured L4 environment](./docs/experiments.md#p-003b-baseline) used CPU paths for Senko feature extraction and clustering.

| Slice | Nano s | Nano CER | 2B s | 2B CER |
|---|---:|---:|---:|---:|
| `smoke_45s` | 1.52 | 45.16% | 2.92 | 29.03% |
| `short_4m` | 3.48 | 19.84% | 5.57 | 14.78% |
| `overlap_3m` | 6.09 | 37.94% | 6.72 | 32.28% |

On the four-minute clip, Nano was faster and 2B had a 5.06 percentage point advantage in CER. On the high-overlap clip, 2B and Nano repeated two-character phrases 42 and 59 times respectively. See the [M4 comparison and limitations](./docs/benchmarks.md#p-003b-comparison-with-m4).

**P-004 L4 experiments** with `--cohere-guard` on the high-overlap clip recorded a drop in 2B CER from 32.28% to 26.35% and in insertions from 100 to 37. Nano kept the original text and its CER stayed at 37.94%. Processing 16 chunks per batch reduced 2B peak Torch memory by 35.8% on the 25-minute meeting and completed the 60-minute synthetic stress test in 73.18 s.

**[P-006B L4 regression](./docs/benchmarks.md#p-006b-l4-regression)** covered 10 groups and 22 measurements with [online access allowed and a different CUDA environment](./docs/experiments.md#p-006b-runtime). On the same three-minute overlap clip, the 2B guard again reduced CER from 32.28% to 26.35%, but mean processing time rose from 7.05 to 10.50 s and DER (±0.25 s) from 21.12% to 21.73%. On the 25-minute meeting, reducing the batch cap from 46 to 16 cut peak Torch memory from 9.043 to 5.805 GiB and increased mean processing time from 16.97 to 22.96 s.

[All 15 M4 runs, full NVIDIA L4 tables, and limitations](./docs/benchmarks.md) cover pyannote, VibeVoice, Hybrid, and both [M4](./docs/benchmarks.md#repetition-guard-opt-in) and [CUDA L4](./docs/benchmarks.md#cuda-repetition-guard-opt-in) repetition guards. [Reproduce the runs](./docs/experiments.md) locally. The report publishes aggregate metrics only.

---

## Documentation, Contributing & Licensing

- [Architecture Design](./docs/architecture.md) · [Benchmarks & Verification Matrix](./docs/benchmarks.md)
- [Experimental Design](./docs/experiments.md) · [Roadmap](./docs/roadmap.md)
- [CUDA Deployment Guide](./deploy/cuda/README.md) · [Contributing Guide](./CONTRIBUTING.md)
- [Third-Party Notices & Licensing Status](./THIRD_PARTY_NOTICES.md)

The original code in this repository is licensed under the [Apache License 2.0](./LICENSE). Third-party software, models and datasets retain their own terms. See [Third-Party Notices](./THIRD_PARTY_NOTICES.md).
