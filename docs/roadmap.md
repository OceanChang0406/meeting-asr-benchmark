# Roadmap

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

M1–M4 denote engineering milestones. Apple M4 denotes hardware. P-003B and P-004 refer to earlier L4 experiments, P-006B to the L4 regression and P-006C to the unmeasured RTX 3090 plan.

| Phase / Milestone | Focus | Status |
|---|---|---|
| **M1** | Apple Silicon MLX/CoreML baselines, CJK alignment patch, pause-aware aligner, experimental hybrid PoC | **Completed (Offline Verified)** |
| **M2** | `CER` / `cpCER` / interval-intersection `DER` scorer, local HTML GT reviewer, hallucination guardrails, fallback adoption telemetry | **Completed (Offline Verified)** |
| **M3** | Modular `src/` backends & pipelines, YAML configs, Linux dependency separation, `AISHELL-4` suite & `smoke_45s` M4 baseline | **Completed (Offline + `smoke_45s` M4)** |
| **M4 (Current)** | CUDA Transformers / vLLM clients, chunk micro-batching (`16`), Docker / Colab L4 / GPUTW scripts, persistent warm harness, concurrency telemetry, provenance & bundle hygiene, 305 tests | **Colab L4 5-Slice Verified; RTX 3090 `vLLM` Pending** |
| **Local meeting review** | `scripts/transcribe_meeting.py` offline import, s2tw display, 127.0.0.1 review and TXT, Markdown, SRT and JSON export | Local tests |
| **Apple M4 evaluation** | [15 AISHELL-4 runs](benchmarks.md) across five slices with an [offline audit](experiments.md#offline-m4-baseline-audit), including a separate synthetic stress test | Measured |
| **NVIDIA L4 evaluation** | [5 AISHELL-4 slices](benchmarks.md#nvidia-l4-cuda-benchmarks) (`smoke_45s`, `short_4m`, `overlap_3m`, `medium_25m`, `long_60m_synthetic`), unguarded baseline + `--cohere-guard` + `micro-batch 16` | Measured, including [P-006B](benchmarks.md#p-006b-l4-regression) with online access allowed |
| **Cohere repetition guard** | Opt-in re-run of MLX & CUDA Cohere chunks stuck in repetition, plus edit-path error attribution diagnostics ([M4](benchmarks.md#repetition-guard-opt-in), [L4](benchmarks.md#cuda-repetition-guard-opt-in)) | Experimental, measured on M4 & L4 |
| **Next Hardware Runs** | GPUTW `RTX 3090` `vLLM` `1/4/8/16` concurrency sweep; live `docker build` | **Awaiting GPU / Docker Host** |
| **P2 (Deferred)** | Native `VibeVoice-ASR` CUDA (`BF16` / selective `NF4`), `Hybrid` CUDA pipeline, multi-worker diarization scaling if telemetry shows `diar_lock` bottleneck | Pending evidence of need |
| **Offline draft comparison** | [Three-draft fusion](benchmarks.md#three-draft-fusion) and [speaker diagnostics](experiments.md#speaker-overlap-counts) | Available for offline evaluation |
| **Licensing** | [Apache License 2.0](../LICENSE) for first-party code | Complete |
