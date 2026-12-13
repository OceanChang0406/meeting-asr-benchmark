# Meeting ASR Benchmark (Apple Silicon Baseline)

[English](./README.md) | [繁體中文](./README.zh-TW.md)

A reproducible multi-speaker Automatic Speech Recognition (ASR) and Speaker Diarization benchmarking harness comparing unified Audio-LLM transcription against decoupled fast ASR + dedicated diarization and an experimental overlap-triggered hybrid router on Apple Silicon.

> **Project Stage Note (Milestone 1 / 4)**: This commit establishes the Apple Silicon inference backends, CJK UTF-8 word-alignment fixes, alignment engine, hybrid overlap routing prototype, and offline unit tests. Automated scoring tools, public dataset evaluation, and cross-platform deployment follow in later milestones.

---

## Architecture Overview

```mermaid
flowchart TD
    A["16 kHz Mono PCM WAV Input"] --> B["Fast Path: Cohere Transcribe 2 (2B / Nano MLX)\n+ CJK UTF-8 / CTC Alignment Patch"]
    A --> C["Fast Path Diarizer: Senko (CoreML CAM++) or pyannote"]
    B --> D["Alignment Engine (src/alignment/aligner.py)\nMax-Overlap + Pause Snap + Micro-Island Smoothing"]
    C --> D
    D --> E{"Overlap Detection\n(pyannote segmentation <= 0.5s+)" }
    E -- "Low Overlap / Within Fast Path" --> F["Fast Path Speaker Transcript"]
    E -- "Experimental Hybrid: Overlaps Selected within Budget" --> G["Sliced Windows -> VibeVoice-ASR 4-bit MLX"]
    G --> H["CAM++ Centroid Cosine Mapping\n-> Window Splice"]
    H --> I["Hybrid Speaker Transcript"]
```

### Supported Backends & Status

| Backend | Components | Status in This Commit | Hardware Target |
|---|---|---|---|
| `vibevoice` | `mlx-community/VibeVoice-ASR-4bit` | **Implemented & Offline-Tested** *(59-min MLX length limit)* | Apple Silicon MLX |
| `cohere-nano-senko` | `mlx-community/cohere-transcribe-2.0-nano-6bit` + `senko` | **Implemented & Offline-Tested** | Apple Silicon MLX + CoreML |
| `cohere-2b-senko` | `mlx-community/cohere-transcribe-2.0-6bit` + `senko` | **Implemented & Offline-Tested** | Apple Silicon MLX + CoreML |
| `cohere-2b-pyannote` | `mlx-community/cohere-transcribe-2.0-6bit` + `pyannote community-1` | **Implemented & Offline-Tested** *(requires gated HF token)* | Apple Silicon MLX + MPS/CPU |
| `hybrid-cohere-vibevoice` | `cohere-2b-senko` + `pyannote` overlap + `VibeVoice` + `CAM++` | **Experimental** *(cost/quality tradeoff under evaluation)* | Apple Silicon MLX + CoreML |

---

## Repository Layout

```text
ASR/
├── .env.example                    # Local cache & path template (copy to .env if needed)
├── pyproject.toml                  # Python 3.12 dependencies managed via uv
├── uv.lock
├── CONTRIBUTING.md
├── LICENSE                         # Apache-2.0
├── THIRD_PARTY_NOTICES.md          # Third-party licenses and attributions
├── README.md / README.zh-TW.md
├── docs/
│   ├── architecture.md
│   ├── benchmarks.md
│   ├── experiments.md
│   └── roadmap.md
├── src/
│   ├── asr/
│   │   └── cohere_patch.py         # CJK UTF-8 byte-fallback reassembly & linear CTC fallback
│   ├── diarization/
│   │   └── pyannote_runner.py      # pyannote community-1 runner with MPS -> CPU fallback
│   ├── alignment/
│   │   └── aligner.py              # Nearest-neighbor, pause-boundary snap, & micro-island smoothing
│   └── routing/
│       ├── overlap_detector.py     # pyannote segmentation overlap windows & budget enforcement
│       └── hybrid_router.py        # WAV slicing, CAM++ speaker centroid mapping, & turn splicing
├── scripts/
│   └── benchmark.py                # Unified Apple Silicon CLI benchmark entrypoint
└── tests/
    └── test_pipeline.py            # 24 offline unit tests (synthetic & mocked fixtures)
```

---

## Quick Start

### 1. Prerequisites
- **OS & Hardware**: macOS on Apple Silicon (`arm64`), `16–32 GB` unified memory recommended (8+ GB needed for 4-bit 7B VibeVoice weights).
- **Toolchain**: Python `>=3.12,<3.13` and `uv`.
- **Audio Format**: Input recordings must be `16 kHz` mono `16-bit PCM WAV`.
- **Offline Model Cache**: Defaults to `$XDG_CACHE_HOME/huggingface` or `~/.cache/huggingface` with offline mode (`HF_HUB_OFFLINE=1`) enabled by default. Pass `--allow-online` on first download, and run `hf auth login` after accepting upstream terms for `pyannote/speaker-diarization-community-1`. Copy `.env.example` to `.env` to customize `HF_HOME`.

### 2. Install & Run Offline Unit Tests (No Private Data or Model Downloads Required)

```bash
uv sync
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

Expected: **24 tests** pass (`OK`).

### 3. Run an Apple Silicon Benchmark on a Local 16 kHz Mono WAV

```bash
# Inspect CLI flags
.venv/bin/python scripts/benchmark.py --help

# Cohere Transcribe 2 2B (6-bit MLX) + Senko (CoreML CAM++)
.venv/bin/python scripts/benchmark.py cohere-2b-senko path/to/audio_16k.wav out_cohere_2b.json \
  --transcript-mode clean --senko-mer-cos 0.81 --allow-online --overwrite

# Experimental Hybrid Mode (Fast Path + pyannote overlap detection + VibeVoice fallback)
.venv/bin/python scripts/benchmark.py hybrid-cohere-vibevoice path/to/audio_16k.wav out_hybrid.json \
  --transcript-mode clean --max-fallback-ratio 0.25 --allow-online --overwrite
```

---

## Results & Known Limitations

- **No Public Dataset Metrics Yet in This Milestone**: Quantitative scoring tools and public dataset benchmarks are introduced in later milestones. Private development logs and proprietary recordings are strictly withheld from this public repository.
- **Char Retention Scope (`v1`)**: `char_retention_ratio` in this commit reflects Fast Path alignment retention (`aligned_non_punct_chars / asr_non_punct_chars`). In `hybrid-cohere-vibevoice`, `v1` propagates the Fast Path ratio rather than recomputing final spliced character retention.
- **Hybrid Tradeoff**: Fallback window overrides are bounded by `max_fallback_ratio` (default `0.25`) and revert empty VibeVoice windows back to Fast Path; single-speaker override guards (`min_override_speakers=2`) and repetition hallucination checks are introduced in Milestone 2.
- **CI Workflow**: `.github/workflows/ci.yml` targets `macos-15` for locked offline unit tests and CLI checks (pre-verified locally; not yet executed on hosted GitHub Actions).

---

## Documentation

- [Architecture Design](./docs/architecture.md)
- [Benchmarks & Verification Status](./docs/benchmarks.md)
- [Experimental Design & Heuristics](./docs/experiments.md)
- [Roadmap](./docs/roadmap.md)
- [Contributing Guide](./CONTRIBUTING.md)
- [Third-Party Notices & Licensing Status](./THIRD_PARTY_NOTICES.md)

---

## License & Attributions

The original code in this repository is licensed under the [Apache License 2.0](./LICENSE). Third-party software, models and datasets retain their own terms. See [Third-Party Notices](./THIRD_PARTY_NOTICES.md).
