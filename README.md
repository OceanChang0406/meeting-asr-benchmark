# Meeting ASR Benchmark (Apple Silicon + Evaluation & Safeguards)

[English](./README.md) | [繁體中文](./README.zh-TW.md)

A reproducible multi-speaker Automatic Speech Recognition (ASR) and Speaker Diarization benchmarking harness comparing unified Audio-LLM transcription against decoupled fast ASR + dedicated diarization and an experimental overlap-triggered hybrid router on Apple Silicon.

> **Project Stage Note (Milestone 2 / 4)**: This commit adds standardized `CER` / `cpCER` / interval-intersection `DER` evaluation tooling, a local HTML Ground Truth reviewer, decoupled Fast-vs-Hybrid character retention metrics, repetition hallucination guardrails, and fallback adoption/waste telemetry. Modular cross-platform refactoring, public dataset integration, and CUDA deployment follow in subsequent milestones.

---

## Architecture Overview

```mermaid
flowchart TD
    A["16 kHz Mono PCM WAV Input"] --> B["Fast Path: Cohere Transcribe 2 (2B / Nano MLX)\n+ CJK UTF-8 / CTC Alignment Patch"]
    A --> C["Fast Path Diarizer: Senko (CoreML CAM++) or pyannote"]
    B --> D["Alignment Engine (src/alignment/aligner.py)\nMax-Overlap + Pause Snap + Micro-Island Smoothing"]
    C --> D
    D --> E{"Overlap Detection\n(pyannote segmentation)"}
    E -- "Low Overlap / Within Fast Path" --> F["Fast Path Speaker Transcript"]
    E -- "Experimental Hybrid: Within Fallback Budget" --> G["Sliced Windows -> VibeVoice-ASR 4-bit MLX"]
    G --> H{"Safeguards:\n>= 2 Speakers & Hallucination Check"}
    H -- "Failed / Single Speaker" --> I["Revert Window to Fast Path"]
    H -- "Passed" --> J["CAM++ Centroid Mapping -> Window Splice"]
    I --> K["Evaluated Output + Adoption Telemetry"]
    J --> K
    K --> L["scripts/score.py (CER / cpCER / DER)"]
```

### Supported Backends & Status

| Backend | Components | Status in This Commit | Hardware Target |
|---|---|---|---|
| `vibevoice` | `mlx-community/VibeVoice-ASR-4bit` | **Implemented & Offline-Tested** *(59-min MLX length limit)* | Apple Silicon MLX |
| `cohere-nano-senko` | `mlx-community/cohere-transcribe-2.0-nano-6bit` + `senko` | **Implemented & Offline-Tested** | Apple Silicon MLX + CoreML |
| `cohere-2b-senko` | `mlx-community/cohere-transcribe-2.0-6bit` + `senko` | **Implemented & Offline-Tested** | Apple Silicon MLX + CoreML |
| `cohere-2b-pyannote` | `mlx-community/cohere-transcribe-2.0-6bit` + `pyannote community-1` | **Implemented & Offline-Tested** *(requires gated HF token)* | Apple Silicon MLX + MPS/CPU |
| `hybrid-cohere-vibevoice` | `cohere-2b-senko` + `pyannote` overlap + `VibeVoice` + `CAM++` | **Experimental** *(safeguards + adoption telemetry enabled; cost/quality tradeoff under evaluation)* | Apple Silicon MLX + CoreML |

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
│   ├── routing/
│   │   ├── overlap_detector.py     # pyannote segmentation overlap windows & budget enforcement
│   │   └── hybrid_router.py        # WAV slicing, CAM++ mapping, hallucination guardrails & adoption telemetry
│   └── eval/
│       └── metrics.py              # CER / cpCER / interval-intersection DER & word-level window slicing
├── scripts/
│   ├── benchmark.py                # Unified Apple Silicon CLI benchmark entrypoint
│   ├── build_gt_reviewer.py        # Local HTML audio review & Ground Truth exporter
│   └── score.py                    # Batch CER / cpCER / DER scorer with boundary-straddle alerts
└── tests/
    ├── test_pipeline.py            # Core alignment, patch, routing & guardrail tests
    └── test_eval.py                # CER / cpCER / DER, window slicing & CLI validation tests
```

---

## Quick Start

### 1. Prerequisites
- **OS & Hardware**: macOS on Apple Silicon (`arm64`), `16–32 GB` unified memory recommended.
- **Toolchain**: Python `>=3.12,<3.13` and `uv`.
- **Audio Format**: `16 kHz` mono `16-bit PCM WAV`.
- **Offline Model Cache**: Defaults to `$XDG_CACHE_HOME/huggingface` or `~/.cache/huggingface` with `HF_HUB_OFFLINE=1`. Pass `--allow-online` on first download, and run `hf auth login` for `pyannote/speaker-diarization-community-1`. Copy `.env.example` to `.env` to customize `HF_HOME`.

### 2. Install & Run Offline Unit Tests (No Private Data or Model Downloads Required)

```bash
uv sync
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

Expected: **46 tests** pass (`OK`).

### 3. Run Inference, Review Ground Truth, and Score Predictions

```bash
# Run Cohere 2B + Senko on a local 16 kHz mono WAV
.venv/bin/python scripts/benchmark.py cohere-2b-senko path/to/audio_16k.wav out_2b.json \
  --transcript-mode clean --senko-mer-cos 0.81 --allow-online --overwrite

# Launch standalone HTML reviewer on a window (e.g., 60s to 135s)
.venv/bin/python scripts/build_gt_reviewer.py \
  --audio path/to/audio_16k.wav --seed out_2b.json \
  --out-html review.html --out-draft gt_draft.json \
  --window-start 60 --window-end 135

# Score one or more predictions against a finalized Ground Truth JSON
.venv/bin/python scripts/score.py gt_final.json out_2b.json \
  --window-start 60 --window-end 135 --collar 0.25 --out score_report.json
```

> Note for `build_gt_reviewer.py`: Draft and exported GT JSONs always normalize `turns` relative to `--window-start` (`0s` to `window_end - window_start`) to match `scripts/score.py --window-start/--window-end`. By default, `--audio` is treated as the full recording on the `--seed` timeline, so HTML playback automatically adds `playback_offset = window_start` (seeking to `window_start + t.start` and stopping at `window_start + t.end`). If `--audio` is already pre-cropped to start at `--window-start`, pass `--audio-is-cropped` (`playback_offset = 0s`).

---

## Results & Known Limitations

- **Evaluation Framework Verified Offline; Public Dataset Integration Next**: All 46 unit tests (`CER`, `cpCER`, interval-intersection `DER`, boundary-straddle checks, reviewer playback offset & scoring alignment, hallucination guards, and CLI validation) pass on synthetic fixtures. Standardized public benchmark datasets and reproducible public results are introduced in the next milestone; private internal metrics remain excluded.
- **Fair Window Slicing (`metrics.py`)**: Word-level backends (`cohere-*`, `hybrid-*`) slice text and diarization turns within `[window_start, window_end]` precisely at word boundaries, while `vibevoice` turn-level text warns on boundary-straddling turns and computes `DER` via exact `[window_start, window_end]` interval intersection.
- **CI Workflow**: `.github/workflows/ci.yml` targets `macos-15` for locked offline tests and CLI checks (pre-verified locally; not yet executed on hosted GitHub Actions).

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
