# Benchmarks & Verification Status (Milestone 4)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## Verified Public Benchmark (`AISHELL-4` `smoke_45s` on Apple M4)

- **Environment**: Apple M4 (32 GB Unified Memory), `mlx-audio==0.6.10`, `senko==0.2.2`, `CoreML`
- **Model & Mode**: `cohere-2b-senko` (`mlx-community/cohere-transcribe-2.0-6bit` @ `5084d9c8cb806833dbd92568fb333dfb12a4c49a`, `transcript_mode=clean`, `senko_segments=merged`, `senko_mer_cos=0.81`)
- **Input Slice**: `data/public/aishell4/audio/smoke_45s.wav` (`L_R004S01C01` channel `0`, `0.0–45.0s`, `45.0s` duration, `7` reference speakers, `0.88%` overlap)

| Metric Category | Measured Value | Denominator / Details | Verification Level |
|---|---|---|---|
| Cold Setup | `3.30s` | ASR `1.32s` + Diarizer `1.98s` | **Measured on Apple M4** |
| Single-Run Processing & `RTF` | `1.54s` / `RTF 0.0343` | Single-run `processing_seconds` excluding setup (`1.46s` ASR + `0.09s` diar + `0.0002s` align; no explicit warmup loop) / `45.0s` | **Measured on Apple M4** |
| Peak Memory | `2.12 GiB` MLX / `2.63 GiB` RSS | `2,276,517,005` MLX bytes / `2,821,308,416` RSS bytes | **Measured on Apple M4** |
| `CER` | `29.03%` | `54` edits (`18` sub, `33` del, `3` ins) / `186` ref chars (`156` hyp chars) | **Measured on Apple M4** |
| `cpCER` | `48.39%` | `90` edits / `186` ref chars (`7` ref speakers vs `1` hyp speaker; raw and merged speaker counts both `1`) | **Measured on Apple M4** |
| `DER (±0.25s)` | `5.56%` | `0.76%` missed + `0.29%` FA + `4.51%` confusion (`31.46s` scored ref speech) | **Measured on Apple M4** |
| `DER (0s strict)` | `18.67%` | `3.89%` missed + `2.73%` FA + `12.05%` confusion (`37.76s` total ref speech) | **Measured on Apple M4** |

## Verification Status Across Targets

| Target / Suite | Verified Locally | Not Yet Executed |
|---|---|---|
| Full offline unit & mock suite (`89` tests) | **89/89 Pass** (repo root & `/tmp`) | — |
| `AISHELL-4` 5-slice checksums (`manifest.json`) | **10/10 SHA-256 Verified** | `short_4m`, `overlap_3m`, `medium_25m`, `long_60m_synthetic` inference |
| CUDA Transformers (`cohere-*-cuda-senko`), `vLLM` HTTP, Colab L4 Notebook, `gpu_benchmark.py` | **Unit / Mock / Shell Syntax Verified** | Live NVIDIA L4 / RTX 3090 / RTX 5090 hardware runs |
| `deploy/cuda/Dockerfile` isolation & bundle contexts | **Context COPY, `.dockerignore` & tar audit verified** | Live `docker build` (requires Docker daemon) |
| `.github/workflows/ci.yml` | **Equivalent commands pre-verified locally** | Remote GitHub Actions runner execution |

## Public Benchmark Data Policy

- Private or proprietary recordings, internal transcripts, and internal statistics are excluded from all commits in this repository.
- Synthetic `long_60m_synthetic` (`AISHELL-4`) is explicitly tagged `stress_test_only` and must not be aggregated with natural multi-speaker accuracy metrics.
