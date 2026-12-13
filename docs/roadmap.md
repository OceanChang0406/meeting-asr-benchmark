# Roadmap

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

| Phase / Milestone | Focus | Status |
|---|---|---|
| **M1** | Apple Silicon MLX/CoreML baselines, CJK alignment patch, pause-aware aligner, experimental overlap-triggered hybrid PoC | **Completed (Offline Verified)** |
| **M2 (Current)** | `CER` / `cpCER` / interval-intersection `DER` scorer, local HTML GT reviewer, hallucination guardrails, fallback adoption/waste telemetry, 46 unit tests | **Completed (Offline Verified)** |
| **M3 (Planned)** | Decoupled multi-platform modules (`src/asr`, `src/diarization`, `src/pipeline`), YAML configs, Linux CUDA dependency separation, reproducible public benchmark dataset | Planned |
| **M4 (Planned)** | CUDA Transformers / vLLM backends, Docker & Colab L4 setup, persistent warm benchmark, ASR-only & End-to-End concurrency harness, provenance metadata | Planned |
| **Future (Unverified)** | Live NVIDIA L4 / RTX 3090 / RTX 5090 hardware runs, VibeVoice CUDA NF4/BF16, Hybrid CUDA pipeline | Awaiting GPU hardware runs |
