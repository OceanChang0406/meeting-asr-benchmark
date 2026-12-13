# Meeting ASR Benchmark (Modular Pipelines & AISHELL-4)

[English](./README.md) | [繁體中文](./README.zh-TW.md)

A modular, cross-platform multi-speaker Automatic Speech Recognition (ASR) and Speaker Diarization benchmarking suite with YAML configuration overrides, CJK UTF-8 word alignment fixes, experimental overlap-triggered hybrid routing, and a reproducible public `AISHELL-4` benchmark dataset pipeline.

> **Project Stage Note (Milestone 3 / 4)**: This commit refactors the monolith CLI into decoupled `src/asr/`, `src/diarization/`, and `src/pipeline/` packages, gates macOS MLX/CoreML dependencies in `pyproject.toml` / `uv.lock`, and adds the public `AISHELL-4` benchmark suite (`62` offline unit tests). Docker, Colab L4, GPUTW orchestration, and persistent warm CUDA benchmarking follow in Milestone 4.

---

## Architecture Overview

```mermaid
flowchart TD
    A["16 kHz Mono PCM WAV Input"] --> B["Fast Path ASR\n(Cohere MLX / CUDA Transformers / vLLM HTTP)"]
    A --> C["Fast Path Diarizer\n(Senko CoreML/CUDA/CPU or pyannote)"]
    B --> D["Alignment Engine (src/alignment/aligner.py)\nMax-Overlap + Pause Snap + Micro-Island Smoothing"]
    C --> D
    D --> E{"Hybrid Mode (Experimental M4)\nOverlap Detection (pyannote)"}
    E -- "Low Overlap / Within Fast Path" --> F["Fast Path Speaker Transcript"]
    E -- "Within Budget + Safeguards" --> G["VibeVoice-ASR 4-bit MLX -> CAM++ Mapping"]
    G --> H["Hybrid Speaker Transcript + Adoption Telemetry"]
    F --> I["scripts/score.py (CER / cpCER / DER)"]
    H --> I
```

### Backend & Verification Status

| Backend | Components | Implementation & Test Status | Hardware Verification |
|---|---|---|---|
| `vibevoice` | `mlx-community/VibeVoice-ASR-4bit` | Implemented & unit-tested *(59-min MLX limit)* | Apple Silicon MLX *(smoke/manual; full AISHELL-4 pending)* |
| `cohere-nano-senko` | Cohere 2 Nano 6-bit MLX + Senko | Implemented & unit-tested | Apple Silicon MLX + CoreML |
| `cohere-2b-senko` | Cohere 2B 6-bit MLX + Senko | Implemented & unit-tested | Verified on M4 with public `AISHELL-4` `smoke_45s` |
| `cohere-2b-pyannote` | Cohere 2B 6-bit MLX + pyannote | Implemented & unit-tested *(gated HF login)* | Apple Silicon MLX + MPS/CPU |
| `hybrid-cohere-vibevoice` | `cohere-2b-senko` + pyannote overlap + VibeVoice + CAM++ | **Experimental** *(safeguards + adoption telemetry)* | Experimental on Apple Silicon |
| `cohere-2b-cuda-senko` | `CohereLabs/cohere-transcribe-2.0` CUDA + Senko | Interface implemented & mock-tested | **Awaiting NVIDIA CUDA hardware** |
| `cohere-nano-cuda-senko` | `CohereLabs/cohere-transcribe-2.0-nano` CUDA + Senko | Interface implemented & mock-tested | **Awaiting NVIDIA CUDA hardware** |
| `cohere-2b-vllm-senko` | vLLM OpenAI HTTP + Senko | Client interface implemented & mock-tested | **Awaiting GPU / vLLM server** |

---

## Repository Layout

```text
ASR/
├── .env.example                    # Local cache & path template (copy to .env if needed)
├── pyproject.toml                  # Python 3.12 deps (Darwin markers + optional [cuda] extra)
├── uv.lock
├── CONTRIBUTING.md
├── LICENSE                         # Apache-2.0
├── THIRD_PARTY_NOTICES.md          # Third-party licenses and attributions
├── README.md / README.zh-TW.md
├── docs/                           # architecture.md, benchmarks.md, experiments.md, roadmap.md
├── configs/
│   ├── m4_default.yaml             # Apple M4 default runtime config (overridable via CLI)
│   └── cuda_default.yaml           # CUDA / vLLM default config (interface defaults; awaiting GPU tests)
├── data/
│   └── public/aishell4/
│       └── manifest.json           # 5 public AISHELL-4 test slices with SHA-256 checksums
├── src/
│   ├── asr/                        # cohere_patch.py, cohere_mlx.py, vibevoice_mlx.py, cohere_vllm.py
│   ├── diarization/                # senko_runner.py, pyannote_runner.py
│   ├── alignment/                  # aligner.py
│   ├── routing/                    # overlap_detector.py, hybrid_router.py
│   ├── pipeline/                   # fast.py, hybrid.py
│   └── eval/                       # metrics.py, aishell4.py
├── scripts/
│   ├── benchmark.py                # Unified CLI (--config YAML + CLI overrides)
│   ├── prepare_aishell4.py         # Reproducible AISHELL-4 downloader & slicer
│   ├── build_gt_reviewer.py        # Standalone HTML review & GT drafting tool
│   └── score.py                    # CER / cpCER / interval-intersection DER scorer
└── tests/                          # 62 offline unit tests across 4 modules (pipeline, eval, refactor, aishell4)
```

---

## Quick Start

### 1. Prerequisites
- **Toolchain**: Python `>=3.12,<3.13` and `uv`.
- **Platforms**: macOS Apple Silicon (`uv sync`) or Linux (`uv sync` / `uv sync --extra cuda --no-dev`; CUDA weights and `senko[nvidia]` require compatible NVIDIA hardware and online downloads).
- **Audio & Cache**: `16 kHz` mono `16-bit PCM WAV`; offline mode (`HF_HUB_OFFLINE=1`) is enabled unless `--allow-online` is passed.

### 2. Install & Run Offline Unit Tests (No Private Data or Model Downloads Required)

```bash
uv sync --frozen
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

Expected: **62 tests** pass (`OK`). Unit tests import modules safely on Linux without importing `mlx`.

### 3. Prepare Public AISHELL-4 Dataset & Score

```bash
# Download & slice the 5 public AISHELL-4 benchmarks (requires internet for Hugging Face download)
.venv/bin/python scripts/prepare_aishell4.py --allow-online

# Run Apple Silicon Fast Mode on smoke_45s using YAML config + CLI overrides
.venv/bin/python scripts/benchmark.py --config configs/m4_default.yaml \
  cohere-2b-senko data/public/aishell4/audio/smoke_45s.wav /tmp/smoke_45s_pred.json \
  --allow-online --overwrite

# Score against public AISHELL-4 Ground Truth
.venv/bin/python scripts/score.py data/public/aishell4/gt/smoke_45s_gt.json /tmp/smoke_45s_pred.json
```

---

## Public Results & Limitations (`AISHELL-4`)

Verified on Apple M4 (32 GB) with `cohere-2b-senko` (`mlx-community/cohere-transcribe-2.0-6bit` rev `5084d9c`, `clean` mode, `senko==0.2.2`, `mer_cos=0.81`) on `data/public/aishell4/audio/smoke_45s.wav` (`L_R004S01C01` channel `0`, `0.0–45.0s`, `7` reference speakers, `0.88%` overlap):

| Slice (`45.0s`) | Spk (Ref/Hyp) | Processing / RTF | Peak MLX | CER (edits/ref) | cpCER | DER ±0.25s (Missed / FA / Conf) | DER 0s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `smoke_45s` (`M4 Measured`) | `7 / 1` | `1.54s` / `0.0343` | `2.12 GiB` | `29.03%` (`54/186`) | `48.39%` (`90/186`) | `5.56%` (`0.76%` / `0.29%` / `4.51%`, denom `31.46s`) | `18.67%` (denom `37.76s`) |

**Key Disclosures & Limitations**:
- In this short `45s` far-field clip, Senko detected `1` speaker (both raw and merged speaker counts were `1` vs. `7` reference speakers), raising speaker-attributed `cpCER` to `48.39%`. Remaining public slices (`short_4m`, `overlap_3m` [28.27% overlap], `medium_25m` [1,500s], and `long_60m_synthetic` [marked `stress_test_only`]) await full M4 and NVIDIA GPU evaluation.
- Private or proprietary recordings and internal stats are excluded from this repository.
- CUDA backends and `.github/workflows/ci.yml` (`ubuntu-latest`) are pre-verified via mocks/offline unit tests locally and have not yet run on hosted GitHub Actions or NVIDIA GPUs.

---

## Documentation & Notices

- [Architecture Design](./docs/architecture.md) · [Benchmarks](./docs/benchmarks.md) · [Experiments](./docs/experiments.md) · [Roadmap](./docs/roadmap.md)
- [Contributing Guide](./CONTRIBUTING.md) · [Third-Party Notices & Licensing Status](./THIRD_PARTY_NOTICES.md)

The original code in this repository is licensed under the [Apache License 2.0](./LICENSE). Third-party software, models and datasets retain their own terms. See [Third-Party Notices](./THIRD_PARTY_NOTICES.md).
