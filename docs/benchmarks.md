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

Both runs completed. Peak MLX memory was 0.85 GiB for Nano and 2.40 GiB for 2B. The 2B run used alignment fallback once. Nano processed audio at 58.7× real time and 2B at 26.7×. The 2B run had fewer substitutions (1,404 vs 2,092) but more insertions (1,259 vs 433). These counts do not identify the cause of insertions; the [repetition guard](#repetition-guard-opt-in) section locates 827 of the 2B insertions in one chunk. Both retained all ASR characters through alignment, which does not imply zero recognition errors.

## Repetition guard (opt-in)

The tables above were produced with the guard off. Three chunks in two slices contain decoder repetition, of three different kinds. In `long_60m_synthetic`, one 31.7 s chunk of the 2B run repeated a single character 637 times after the decoder used its whole 1024-token budget, and the alignment fallback then spread the text across the chunk. 827 of that run's 1,259 insertions fall inside this window. In `overlap_3m`, one 30.7 s chunk of the 2B run repeated a two-character phrase 42 times without exhausting the budget or needing the fallback. 65 of that run's 94 insertions fall inside this window; the run has 61 more insertions than the Nano run on the same slice (94 vs 33), and outside the window both have 29. The Nano run of `long_60m_synthetic` repeated a phrase 34 times in one 30.0 s chunk, also without exhausting the budget. [`scripts/attribute_errors.py`](experiments.md#opt-in-repetition-guard-for-the-mlx-cohere-backends) replays the scorer's edit path to locate such errors. It refuses to attribute anything when the replayed counts differ from the scorer.

With `--cohere-guard`, each of these chunks was re-run as two halves and replaced, because both halves and the joined text decoded without repetition. Paired runs use the settings above: one run with the guard off and one with it on. Five of the 13 paired runs triggered: the three chunks above, with the `overlap_3m` chunk occurring in three backends that share the 2B transcription.

| Slice | Backend | Re-run audio s | CER off → on | Insertions off → on | cpCER off → on | DER ±0.25 s off → on | Chunks re-run / adopted |
|---|---|---:|---:|---:|---:|---:|---:|
| `overlap_3m` | `cohere-2b-senko` | 30.7 | 32.28% → 25.79% | 94 → 31 | 38.31% → 32.10% | 21.60% → 21.77% | 1 / 1 |
| `overlap_3m` | `cohere-2b-pyannote` | 30.7 | 32.28% → 25.79% | 94 → 31 | 39.89% → 34.14% | 22.14% → 22.32% | 1 / 1 |
| `overlap_3m` | `hybrid-cohere-vibevoice` | 30.7 | 35.53% → 29.04% | 92 → 29 | 39.61% → 33.40% | 22.63% → 22.80% | 1 / 1 |
| `long_60m_synthetic` | `cohere-2b-senko` | 31.7 | 23.91% → 18.35% | 1,259 → 445 | 43.35% → 37.99% | 16.98% → 16.98% | 1 / 1 |
| `long_60m_synthetic` | `cohere-nano-senko` | 30.0 | 23.05% → 22.85% | 433 → 426 | 41.87% → 41.56% | 16.99% → 17.00% | 1 / 1 |

- The long repetition is gone. The longest run of one character in the 2B transcript fell from 637 to 4, and that run no longer needed the alignment fallback. Deletions rose by 23 for 2B on the long input, by 33 for Nano and by 8 on `overlap_3m`. Comparing the two edit paths reference character by reference character: for 2B the 23 were all substitutions before, and for Nano 32 were substitutions and 1 was a match. On `overlap_3m`, 16 deletions were added (13 substitutions, 3 matches) and 8 disappeared (6 matches, 2 substitutions). The replacement text is shorter than the repeated text, so reference characters it had been aligned to now count as missing.
- The other eight paired runs (`smoke_45s`, four on `short_4m`, `overlap_3m` with Nano and two on `medium_25m`) re-ran nothing. Their text, word timestamps, speaker turns and scores were identical with the guard on and off.
- Changes stay inside the re-run windows. Speaker labels and the speaker mapping behind DER and cpCER were identical in every paired run. DER on `overlap_3m` rose by 0.17 to 0.18 percentage points because the replacement words leave short gaps that the repeated text had covered: missed speech grew by about 0.25 s of 146 s, and speaker confusion did not change.
- Guard cost. The processing time of a guard-on run already contains both parts of the guard: the sub-inferences and the rest of the guard stage (re-reading the audio, scanning the chunks, validating and splicing). The table sets that cost against the guard-off processing time of the same runs. It is a share of processing time, not an end-to-end slowdown: run-to-run variation of the processing time is larger than the guard cost, and a guard-on run is not consistently slower than its guard-off counterpart. The batches were measured separately and are not combined.

| Batch | Runs | Sub-inferences + rest of the guard (s) | Guard-off processing of the same runs (s) | Share |
|---|---:|---:|---:|---:|
| Paired runs above | 13 | 5.3646 + 0.3017 = 5.6663 | 396.28 | 1.43% |
| The five triggered runs, run again | 5 | 5.5918 + 0.2151 = 5.8069 | 255.17 | 2.28% |
| The five triggered runs and one untriggered control, run again | 6 | 5.6647 + 0.2047 = 5.8694 | 263.66 | 2.23% |

- In the paired runs the two sub-inferences took 0.47 s to 1.24 s per triggered run. The rest of the guard stage took at most 0.04 s in the eight runs that re-ran nothing and 0.11 s on the hour-long 2B run.
- Hybrid keeps its own VibeVoice step. Its CER fell by the same 6.49 points as 2B + Senko and stayed 3.25 points above it, as in the baseline.
- The signals read the recognized text, so a regularly patterned string such as a code read aloud can trigger a re-run. When the joined text still trips a repetition signal, the re-run changed nothing and the original chunk is kept and flagged. The guard is experimental and off by default.

## Verification Status Across Targets

| Target / Suite | Verified | Not Yet Executed |
|---|---|---|
| Full offline unit & mock suite (`183` tests) | **183/183 Pass** (repo root & `/tmp`) | — |
| Cohere repetition guard (`--cohere-guard`, opt-in) | **13 paired M4 runs** ([table](#repetition-guard-opt-in)) | — |
| `AISHELL-4` 5-slice checksums (`manifest.json`) | **10/10 SHA-256 Verified**; the five slices were also rebuilt offline from the downloaded source files with identical digests | — |
| CUDA Transformers (`cohere-*-cuda-senko`), `vLLM` HTTP, Colab L4 Notebook, `gpu_benchmark.py` | **Unit / Mock / Shell Syntax Verified.** Offline: the notebook's cells run against a stand-in interpreter, both CUDA backends run through the real CLI with stand-in weights and their saved runs score with `scripts/score.py`, and the GPU-model gate (`--require-gpu`) passes an L4 and stops a T4 or a CPU runtime on a simulated GPU report | Live NVIDIA L4 / RTX 3090 / RTX 5090 hardware runs |
| `deploy/cuda/Dockerfile` isolation & bundle contexts | **Context COPY, `.dockerignore` & tar audit verified** | Live `docker build` (requires Docker daemon) |
| `.github/workflows/ci.yml` | [Hosted CI passed on the baseline](https://github.com/OceanChang0406/meeting-asr-benchmark/actions/runs/49129722083) | — |

## Public Benchmark Data Policy

- Private or proprietary recordings, internal transcripts, and internal statistics are excluded from all commits in this repository.
- Synthetic `long_60m_synthetic` (`AISHELL-4`) is explicitly tagged `stress_test_only` and must not be aggregated with natural multi-speaker accuracy metrics.
