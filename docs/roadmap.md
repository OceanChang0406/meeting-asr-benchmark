# Roadmap

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

| Phase / Milestone | Focus | Status |
|---|---|---|
| **M1** | Apple Silicon MLX/CoreML baselines, CJK alignment patch, pause-aware aligner, experimental hybrid PoC | **Completed (Offline Verified)** |
| **M2** | `CER` / `cpCER` / interval-intersection `DER` scorer, local HTML GT reviewer, hallucination guardrails, fallback adoption telemetry | **Completed (Offline Verified)** |
| **M3** | Modular `src/` backends & pipelines, YAML configs, Linux dependency separation, `AISHELL-4` suite & `smoke_45s` M4 baseline | **Completed (Offline + `smoke_45s` M4)** |
| **M4 (Current)** | CUDA Transformers / vLLM clients, Docker / Colab L4 / GPUTW scripts, persistent warm harness, concurrency telemetry, provenance & bundle hygiene, 183 tests | **Completed (Offline & Mock Verified; GPU Hardware Pending)** |
| **Apple M4 evaluation** | [15 AISHELL-4 runs](benchmarks.md) across five slices, including a separate synthetic stress test | Measured |
| **Cohere repetition guard** | Opt-in re-run of MLX Cohere chunks stuck in repetition, plus edit-path error attribution diagnostics ([results](benchmarks.md#repetition-guard-opt-in)) | Experimental, measured on M4 |
| **Next Hardware Runs** | Colab L4 `AISHELL-4` Fast Mode baselines (`smoke_45s`, `short_4m`, `overlap_3m`); GPUTW `RTX 3090` `vLLM` `1/4/8/16` concurrency sweep; live `docker build` | **Awaiting GPU / Docker Host** |
| **P2 (Planned)** | Native `VibeVoice-ASR` CUDA (`BF16` / selective `NF4`), `Hybrid` CUDA pipeline, multi-worker diarization scaling if telemetry shows `diar_lock` bottleneck | Planned after Fast Mode GPU baselines |
| **Licensing** | [Apache License 2.0](../LICENSE) for first-party code | Complete |
