# Meeting ASR Benchmark

[English](./README.md) | [繁體中文](./README.zh-TW.md)

A reproducible multi-speaker Automatic Speech Recognition (ASR) and Speaker Diarization benchmarking suite built for **Apple Silicon (MLX + CoreML)** with modular **NVIDIA CUDA / vLLM** deployment scaffolding, CJK UTF-8 word alignment fixes, standardized `CER` / `cpCER` / interval-intersection `DER` scoring, an experimental overlap-triggered hybrid router, and a public `AISHELL-4` benchmark pipeline.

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
    F --> I["scripts/score.py & provenance.py"]
    H --> I
```

---

## Capabilities & Verification Status

> **Important Distinction**: Only Apple Silicon (`M4`) offline unit tests and the public `AISHELL-4` `smoke_45s` `cohere-2b-senko` run have real hardware measurements in this repository. **All NVIDIA CUDA, Colab L4, and vLLM backends are unit/mock-verified only and await live GPU hardware validation.** Live `docker build` has not yet been tested locally (no Docker daemon running), and CI workflows are pre-verified locally rather than on hosted GitHub Actions.

| Backend | Components | Implementation & Tests | Hardware Status |
|---|---|---|---|
| `vibevoice` | `mlx-community/VibeVoice-ASR-4bit` | Implemented & unit-tested *(59-min MLX limit)* | Apple Silicon MLX *(public AISHELL-4 run pending)* |
| `cohere-nano-senko` | Cohere 2 Nano 6-bit MLX + Senko | Implemented & unit-tested | Apple Silicon MLX + CoreML |
| `cohere-2b-senko` | Cohere 2B 6-bit MLX + Senko | Implemented & unit-tested | **Verified on Apple M4 (`AISHELL-4` `smoke_45s`)** |
| `cohere-2b-pyannote` | Cohere 2B 6-bit MLX + pyannote | Implemented & unit-tested *(gated HF login)* | Apple Silicon MLX + MPS/CPU |
| `hybrid-cohere-vibevoice` | `cohere-2b-senko` + pyannote + VibeVoice + CAM++ | **Experimental** *(hallucination & adoption guards)* | Experimental on Apple Silicon |
| `cohere-2b-cuda-senko` | `CohereLabs/cohere-transcribe-2.0` + Senko | Implemented & mock-tested *(warm loop + provenance)* | **Awaiting Colab L4 / NVIDIA GPU** |
| `cohere-nano-cuda-senko` | `CohereLabs/cohere-transcribe-2.0-nano` + Senko | Implemented & mock-tested | **Awaiting Colab L4 / NVIDIA GPU** |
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
│   └── cuda_default.yaml           # NVIDIA CUDA / vLLM default config (interface defaults; awaiting GPU tests)
├── data/
│   └── public/aishell4/
│       └── manifest.json           # 5 public AISHELL-4 test slices & SHA-256 checksums
├── deploy/cuda/                    # Dockerfile, check_env.py (--require-cuda), Colab L4 notebook, GPUTW & vLLM scripts
├── src/
│   ├── asr/                        # cohere_patch.py, cohere_mlx.py, vibevoice_mlx.py, cohere_vllm.py
│   ├── diarization/                # senko_runner.py, pyannote_runner.py
│   ├── alignment/                  # aligner.py
│   ├── routing/                    # overlap_detector.py, hybrid_router.py
│   ├── pipeline/                   # fast.py, hybrid.py
│   └── eval/                       # metrics.py, aishell4.py, provenance.py
├── scripts/
│   ├── benchmark.py                # Unified Apple M4 / CUDA / vLLM CLI + YAML overrides
│   ├── gpu_benchmark.py            # Persistent cold/warm GPU harness, concurrency telemetry & provenance
│   ├── export_deploy_bundle.py     # Tracked-intersection clean tarball exporter (strips UID/GID & symlinks)
│   ├── prepare_aishell4.py         # Reproducible AISHELL-4 downloader & slicer
│   ├── build_gt_reviewer.py        # Standalone HTML audio review & Ground Truth exporter
│   └── score.py                    # CER / cpCER / interval-intersection DER scorer
└── tests/                          # 89 offline unit & mock tests across 7 modules
```

---

## Quick Start

### 1. Hardware & Software Prerequisites
- **Toolchain**: Python `>=3.12,<3.13` and `uv`.
- **Apple Silicon M4**: macOS `arm64` (`uv sync`).
- **Linux / NVIDIA CUDA**: `uv sync --extra cuda --no-dev` plus Hugging Face `transformers` main branch and `senko[nvidia]` (see [`deploy/cuda/README.md`](./deploy/cuda/README.md)); live GPU execution requires NVIDIA CUDA drivers and network access for model downloads.
- **Audio & Cache**: Inputs must be `16 kHz` mono `16-bit PCM WAV`. Offline cache mode (`HF_HUB_OFFLINE=1`) is enforced by default; pass `--allow-online` on first model download, and `hf auth login` for gated `pyannote/speaker-diarization-community-1`. Copy `.env.example` to `.env` if customizing `HF_HOME`.

### 2. Run All Offline Unit Tests (No Private Data, GPU, or Model Downloads Required)

```bash
uv sync --frozen
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

Expected: **89 tests** pass (`OK`). All CLI/pipeline modules import cleanly on Linux without importing `mlx`.

### 3. Reproduce Public `AISHELL-4` Pipeline & Check Environment

```bash
# Verify GPU/CPU environment (add --require-cuda on GPU nodes before downloading assets)
.venv/bin/python deploy/cuda/check_env.py --out /tmp/env_check.json

# Download and slice public AISHELL-4 benchmarks (requires internet)
.venv/bin/python scripts/prepare_aishell4.py --allow-online

# Run Apple M4 Fast Mode on smoke_45s and score against Ground Truth
.venv/bin/python scripts/benchmark.py --config configs/m4_default.yaml \
  cohere-2b-senko data/public/aishell4/audio/smoke_45s.wav /tmp/smoke_45s_pred.json \
  --allow-online --overwrite
.venv/bin/python scripts/score.py data/public/aishell4/gt/smoke_45s_gt.json /tmp/smoke_45s_pred.json

# Build a clean deployment bundle (.tar.gz) for Colab L4 / remote GPU
.venv/bin/python scripts/export_deploy_bundle.py --out /tmp/asr_deploy_bundle.tar.gz
```

See [`deploy/cuda/README.md`](./deploy/cuda/README.md) for Colab L4 Notebook, `start_vllm_cohere.sh`, and `run_gputw_benchmark.sh` instructions.

---

## Public Results & Limitations (`AISHELL-4`)

Verified on Apple M4 (32 GB) with `cohere-2b-senko` (`mlx-community/cohere-transcribe-2.0-6bit` rev `5084d9c`, `clean` mode, `senko==0.2.2`, `mer_cos=0.81`) on `data/public/aishell4/audio/smoke_45s.wav` (`L_R004S01C01` channel `0`, `0.0–45.0s`, `7` reference speakers, `0.88%` overlap):

| Slice (`45.0s`) | Spk (Ref/Hyp) | Processing / RTF | Peak MLX | CER (edits/ref) | cpCER | DER ±0.25s (Missed / FA / Conf) | DER 0s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `smoke_45s` (`M4 Measured`) | `7 / 1` | `1.54s` / `0.0343` | `2.12 GiB` | `29.03%` (`54/186`) | `48.39%` (`90/186`) | `5.56%` (`0.76%` / `0.29%` / `4.51%`, denom `31.46s`) | `18.67%` (denom `37.76s`) |

**Disclosures & Limitations**:
- In `smoke_45s` (far-field `7`-speaker meeting clip), Senko output `1` speaker (both raw and merged speaker counts were `1` vs. `7` reference speakers), raising speaker-attributed `cpCER` to `48.39%`. Remaining public slices (`short_4m`, `overlap_3m`, `medium_25m`, and synthetic `long_60m_synthetic` marked `stress_test_only`) plus all NVIDIA CUDA/Colab L4/vLLM measurements await hardware execution.
- Private or proprietary recordings, transcripts, and internal statistics are intentionally withheld from this repository.

---

## Documentation, Contributing & Licensing

- [Architecture Design](./docs/architecture.md) · [Benchmarks & Verification Matrix](./docs/benchmarks.md)
- [Experimental Design](./docs/experiments.md) · [Roadmap](./docs/roadmap.md)
- [CUDA Deployment Guide](./deploy/cuda/README.md) · [Contributing Guide](./CONTRIBUTING.md)
- [Third-Party Notices & Licensing Status](./THIRD_PARTY_NOTICES.md)

The original code in this repository is licensed under the [Apache License 2.0](./LICENSE). Third-party software, models and datasets retain their own terms. See [Third-Party Notices](./THIRD_PARTY_NOTICES.md).
