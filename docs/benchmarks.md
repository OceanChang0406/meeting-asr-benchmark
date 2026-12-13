# AISHELL-4 benchmarks on Apple M4

[English](../README.md) · [繁體中文](../README.zh-TW.md) · [Run the experiment](experiments.md) · [Slice manifest](../data/public/aishell4/manifest.json)

On the 25-minute meeting, 2B made 297 fewer character edits than Nano, at a cost of 27.30 additional seconds. On the high-overlap clip, Nano had the lowest CER and VibeVoice had the lowest speaker-attributed error (cpCER). Every run returned fewer speaker labels than the reference.

## Reading the results

- Apple M4, 32 GB unified memory. Each row represents one process and one run. Setup is reported separately. Process time excludes setup and scoring. RTF is processing seconds divided by audio seconds. Peak RSS measures process memory.
- CER counts character edits relative to reference characters. cpCER groups text by speaker and minimizes edits over speaker assignments. DER measures missed speech, false alarms and speaker confusion relative to reference speech time. Both a ±0.25 s boundary collar and strict scoring without a collar are shown. Lower is better for all four error rates.
- The 45 s, 4 min and 25 min inputs start at the same point in one meeting. The high-overlap clip comes from a second meeting. Results share source audio and should not be averaged as independent trials.

## Natural meeting slices

### `smoke_45s` · 45 s · 0.88% overlap

| Backend | Setup s | Process s | RTF | Peak RSS GiB | Speakers ref/out | CER | cpCER | DER ±0.25 s | DER strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cohere-2b-senko` | 3.30 | 1.54 | 0.0343 | 2.63 | 7/1 | 29.03% | 48.39% | 5.56% | 18.67% |

Both raw and merged Senko labels contained one speaker. CER was 54 edits over 186 reference characters. Peak MLX memory was 2.12 GiB. With the collar, missed speech (0.76%), false alarms (0.29%) and speaker confusion (4.51%) contributed to DER. A low collared DER can coexist with a large speaker-count error.

### `short_4m` · 240 s · 0.93% overlap

| Backend | Setup s | Process s | RTF | Peak RSS GiB | Speakers ref/out | CER | cpCER | DER ±0.25 s | DER strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cohere-2b-senko` | 4.78 | 8.11 | 0.0338 | 3.02 | 7/3 | 14.98% | 17.31% | 2.95% | 8.93% |
| `cohere-nano-senko` | 2.43 | 3.34 | 0.0139 | 1.49 | 7/3 | 19.94% | 21.15% | 3.15% | 9.47% |
| `cohere-2b-pyannote` | 3.51 | 24.76 | 0.1031 | 3.05 | 7/2 | 14.98% | 24.49% | 7.53% | 13.61% |
| `hybrid-cohere-vibevoice` | 5.63 | 11.89 | 0.0495 | 4.93 | 7/3 | 14.98% | 17.31% | 2.95% | 8.93% |
| `vibevoice` | 3.15 | 90.86 | 0.3786 | 5.82 | 7/3 | 22.17% | 24.60% | 4.59% | 8.77% |

Hybrid rejected its only rerun under the single-speaker guard. It spent 2.99 s on the discarded inference and matched the 2B + Senko scores.

### `overlap_3m` · 180 s · 28.27% overlap

| Backend | Setup s | Process s | RTF | Peak RSS GiB | Speakers ref/out | CER | cpCER | DER ±0.25 s | DER strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cohere-2b-senko` | 2.33 | 6.60 | 0.0366 | 2.89 | 5/3 | 32.28% | 38.31% | 21.60% | 30.13% |
| `cohere-nano-senko` | 1.86 | 2.99 | 0.0166 | 1.35 | 5/3 | 30.61% | 35.06% | 21.37% | 29.71% |
| `cohere-2b-pyannote` | 3.31 | 18.56 | 0.1031 | 3.10 | 5/3 | 32.28% | 39.89% | 22.14% | 30.78% |
| `hybrid-cohere-vibevoice` | 7.25 | 22.42 | 0.1246 | 4.76 | 5/3 | 35.53% | 39.61% | 22.63% | 31.50% |
| `vibevoice` | 4.67 | 87.42 | 0.4857 | 5.80 | 5/4 | 33.67% | 31.45% | 30.18% | 37.00% |

Hybrid reran one of three candidates and accepted the replacement (17.10% of the audio). Compared with 2B + Senko, total character edits rose from 348 to 383 and deletions from 151 to 185. Acceptance alone did not predict better accuracy.

### `medium_25m` · 1,500 s · 1.39% overlap

| Backend | Setup s | Process s | RTF | Peak RSS GiB | Speakers ref/out | CER | cpCER | DER ±0.25 s | DER strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cohere-2b-senko` | 3.15 | 53.17 | 0.0354 | 4.75 | 7/6 | 20.74% | 28.52% | 8.77% | 15.06% |
| `cohere-nano-senko` | 2.50 | 25.87 | 0.0172 | 3.20 | 7/6 | 25.89% | 32.77% | 8.59% | 14.88% |

Against 5,771 reference characters, Nano made 1,494 edits and 2B made 1,197. Substitutions fell from 939 to 637. Both systems returned six speaker labels.

## Synthetic stress test

### `long_60m_synthetic` · 3,600 s · 6.14% overlap

Two sessions are concatenated and speaker labels are scoped to each session. The accuracy columns below are diagnostics only. This input cannot establish performance on an uninterrupted one-hour meeting or sustained service capacity.

| Backend | Setup s | Process s | RTF | Peak RSS GiB | Speakers ref/out | CER | cpCER | DER ±0.25 s | DER strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cohere-2b-senko` | 2.22 | 135.04 | 0.0375 | 6.30 | 12/10 | 23.91% | 43.35% | 16.98% | 23.53% |
| `cohere-nano-senko` | 1.91 | 61.31 | 0.0170 | 4.81 | 12/10 | 23.05% | 41.87% | 16.99% | 23.55% |

Both runs completed. Peak MLX memory was 0.85 GiB for Nano and 2.40 GiB for 2B. The 2B run used alignment fallback once. Nano processed audio at 58.7× real time and 2B at 26.7×. The 2B run had fewer substitutions (1,404 vs 2,092) but more insertions (1,259 vs 433). These counts do not identify the cause of insertions. Both retained all ASR characters through alignment, which does not imply zero recognition errors.

## Verification Status Across Targets

| Target / Suite | Verified | Not Yet Executed |
|---|---|---|
| Full offline unit & mock suite (`89` tests) | **89/89 Pass** (repo root & `/tmp`) | — |
| `AISHELL-4` 5-slice checksums (`manifest.json`) | **10/10 SHA-256 Verified** | — |
| CUDA Transformers (`cohere-*-cuda-senko`), `vLLM` HTTP, Colab L4 Notebook, `gpu_benchmark.py` | **Unit / Mock / Shell Syntax Verified** | Live NVIDIA L4 / RTX 3090 / RTX 5090 hardware runs |
| `deploy/cuda/Dockerfile` isolation & bundle contexts | **Context COPY, `.dockerignore` & tar audit verified** | Live `docker build` (requires Docker daemon) |
| `.github/workflows/ci.yml` | [Hosted CI passed on the baseline](https://github.com/OceanChang0406/meeting-asr-benchmark/actions/runs/49129722083) | — |

## Public Benchmark Data Policy

- Private or proprietary recordings, internal transcripts, and internal statistics are excluded from all commits in this repository.
- Synthetic `long_60m_synthetic` (`AISHELL-4`) is explicitly tagged `stress_test_only` and must not be aggregated with natural multi-speaker accuracy metrics.
