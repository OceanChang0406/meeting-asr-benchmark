# Roadmap

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

| Phase / Milestone | Focus | Status |
|---|---|---|
| **M1** | Apple Silicon MLX/CoreML baselines, CJK alignment patch, pause-aware aligner, experimental hybrid PoC | **Completed (Offline Verified)** |
| **M2** | `CER` / `cpCER` / interval-intersection `DER` scorer, local HTML GT reviewer, hallucination guardrails, fallback adoption telemetry | **Completed (Offline Verified)** |
| **M3 (Current)** | Modular `src/` backends & pipelines, YAML configs, Linux platform dependency separation, reproducible `AISHELL-4` suite & `smoke_45s` M4 baseline, 62 unit tests | **Completed (Offline + `smoke_45s` M4)** |
| **M4 (Planned)** | Docker / Colab L4 / GPUTW deployment tooling, `gpu_benchmark.py` persistent warm loop & ASR-only/E2E concurrency telemetry, provenance metadata | Planned |
| **Future (Unverified)** | Live NVIDIA L4 / RTX 3090 / RTX 5090 hardware benchmarks, VibeVoice CUDA NF4/BF16, Hybrid CUDA pipeline | Awaiting GPU hardware runs |
