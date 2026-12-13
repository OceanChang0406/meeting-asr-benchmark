# Roadmap

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

| Phase / Milestone | Focus | Status |
|---|---|---|
| **M1 (Current)** | Apple Silicon MLX/CoreML baselines, CJK alignment patch, pause-aware aligner, experimental overlap-triggered hybrid PoC, 24 offline unit tests | **Completed (Offline Verified)** |
| **M2 (Planned)** | `CER` / `cpCER` / interval-intersection `DER` scorer, local HTML ground truth reviewer, single-speaker override guard (`min_override_speakers=2`), VibeVoice repetition hallucination guardrails, fallback adoption/waste telemetry | Planned |
| **M3 (Planned)** | Decoupled multi-platform modules (`src/asr`, `src/diarization`, `src/pipeline`), YAML configs, Linux CUDA dependency separation, reproducible public benchmark dataset | Planned |
| **M4 (Planned)** | CUDA Transformers / vLLM backends, Docker & Colab L4 setup, persistent warm benchmark, ASR-only & End-to-End concurrency harness, provenance metadata | Planned |
| **Future (Unverified)** | Live NVIDIA L4 / RTX 3090 / RTX 5090 hardware runs, VibeVoice CUDA NF4/BF16, Hybrid CUDA pipeline | Awaiting GPU hardware runs |

## Explicitly Out of Scope

- **Cross-model speculative decoding** between different Chinese tokenizers (punctuation, simplified/traditional, and floating-point boundary mismatches degrade token acceptance).
- **Model fine-tuning / LoRA** prior to completing reproducible public dataset CUDA baselines.
