# Benchmarks & Verification Status (Milestone 3)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## Verified Public Benchmark (`AISHELL-4` `smoke_45s` on Apple M4)

- **Environment**: Apple M4 (32 GB Unified Memory), `mlx-audio==0.6.10`, `senko==0.2.2`, `CoreML`
- **Model & Mode**: `cohere-2b-senko` (`mlx-community/cohere-transcribe-2.0-6bit` @ `5084d9c8cb806833dbd92568fb333dfb12a4c49a`, `transcript_mode=clean`, `senko_segments=merged`, `senko_mer_cos=0.81`)
- **Input Slice**: `data/public/aishell4/audio/smoke_45s.wav` (`L_R004S01C01` channel `0`, `0.0–45.0s`, `45.0s` duration, `7` reference speakers, `0.88%` overlap)

| Metric Category | Measured Value | Denominator / Details | Status |
|---|---|---|---|
| Cold Setup | `3.30s` | ASR `1.32s` + Diarizer `1.98s` | Measured on M4 |
| Single-Run Processing & `RTF` | `1.54s` / `RTF 0.0343` | Single-run `processing_seconds` excluding setup (`1.46s` ASR + `0.09s` diar + `0.0002s` align; no explicit warmup loop) / `45.0s` audio | Measured on M4 |
| Peak Memory | `2.12 GiB` MLX / `2.63 GiB` RSS | `2,276,517,005` MLX bytes / `2,821,308,416` RSS bytes | Measured on M4 |
| `CER` | `29.03%` | `54` edits (`18` sub, `33` del, `3` ins) over `186` ref chars (`156` hyp chars) | Measured on M4 |
| `cpCER` | `48.39%` | `90` edits over `186` ref chars (`7` ref speakers vs `1` hyp speaker; raw and merged speaker counts both `1`) | Measured on M4 |
| `DER (±0.25s)` | `5.56%` | `0.76%` missed + `0.29%` FA + `4.51%` confusion (`31.46s` scored ref speech) | Measured on M4 |
| `DER (0s strict)` | `18.67%` | `3.89%` missed + `2.73%` FA + `12.05%` confusion (`37.76s` total ref speech) | Measured on M4 |

## Public Dataset Slices Defined in `manifest.json`

| Slice | Duration | Source Session(s) | Speakers | Overlap | Hardware Benchmark Status |
|---|---:|---|---:|---:|---|
| `smoke_45s` | `45.0s` | `L_R004S01C01` (ch0) | `7` | `0.88%` | **Measured on M4** (`cohere-2b-senko`); CUDA pending |
| `short_4m` | `240.0s` | `L_R004S01C01` (ch0) | `7` | `0.93%` | Audio & GT prepared via `prepare_aishell4.py`; runs pending |
| `overlap_3m` | `180.0s` | `S_R003S04C01` (ch0) | `5` | `28.27%` | Audio & GT prepared via `prepare_aishell4.py`; runs pending |
| `medium_25m` | `1500.0s` | `L_R004S01C01` (ch0) | `7` | `1.39%` | Audio & GT prepared via `prepare_aishell4.py`; runs pending |
| `long_60m_synthetic` | `3600.0s` | `L_R004S01C01` + `S_R003S04C01` | `12` | `6.14%` | Marked **`stress_test_only`** (`synthetic_concat: true`); throughput stress only |

> All CUDA Transformers (`cohere-*-cuda-senko`), `vLLM` (`cohere-2b-vllm-senko`), and Linux CI checks are mock/unit verified only (**62 offline unit tests pass**) and await live GPU hardware validation.
