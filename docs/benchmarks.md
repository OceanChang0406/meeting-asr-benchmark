# AISHELL-4 benchmarks on Apple M4 and NVIDIA L4

[English](../README.md) · [繁體中文](../README.zh-TW.md) · [Run the experiment](experiments.md) · [Slice manifest](../data/public/aishell4/manifest.json)

On the 25-minute meeting on M4, 2B made 297 fewer character edits than Nano, at a cost of 27.30 additional seconds. Among the unguarded M4 runs on the high-overlap clip, Nano had the lowest CER and VibeVoice had the lowest speaker-attributed error (cpCER). Both M4 Cohere + Senko models returned fewer speakers than the reference on that clip. In P-004 on NVIDIA L4 (CUDA `bfloat16`), opt-in `--cohere-guard` cut 2B `overlap_3m` CER from `32.28%` to `26.35%`, and chunk micro-batching (`max_chunks_per_batch=16`) lowered 25-minute 2B peak Torch VRAM by `35.8%` (`9.043` to `5.805 GiB`) and unlocked 60-minute inference at `49.2×` real time (`73.18 s`). The [P-006B regression](#p-006b-l4-regression) reproduced the CER and peak memory changes in a different runtime. Its single 2B synthetic run took 69.94 s.

## Reading the results

To compare saved M4 predictions under the current scorer, follow the [offline audit instructions](experiments.md#offline-m4-baseline-audit). The original tables remain unchanged. See the [rescoring results](#offline-rescoring-of-saved-m4-predictions) for the differences.

- Apple M4, 32 GB unified memory. Each row represents one process and one run. Setup is reported separately. Process time excludes setup and scoring. RTF is processing seconds divided by audio seconds. Peak RSS measures process memory.
- CER counts character edits relative to reference characters. cpCER groups text by speaker and minimizes edits over speaker assignments. DER measures missed speech, false alarms and speaker confusion relative to reference speech time. Both a ±0.25 s boundary collar and strict scoring without a collar are shown. Lower is better for all four error rates.
- In the current `scripts/score.py`, `compute_cpcer` counts each normalized character of unassigned speech (`speaker=None`, excluding non-speech events) as a mandatory insertion and excludes it from speaker matching. The M4, P-003B, P-004 and P-006B tables retain their original cpCER scores from the previous scorer, so compare new scores directly only when both runs have no unassigned speech (`unassigned_words == 0` or `unassigned_speech_segments == 0`, as applicable) or after rescoring the original prediction JSON with the current scorer.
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

## Offline rescoring of saved M4 predictions

We rescored the same 15 unguarded predictions with the [current scorer](../scripts/score.py). Of the 14 with a saved score report, 11 had identical cpCER and three changed. For the 45-second clip only the published precision was available for comparison. The new cpCER of 0.483871 agrees with the published 48.39%.

| Slice | Backend | Original cpCER (ratio) | Current cpCER (ratio) | Additional insertion edits |
|---|---|---:|---:|---:|
| `medium_25m` | `cohere-nano-senko` | 0.327673 | 0.327846 | 1 |
| `long_60m_synthetic` | `cohere-nano-senko` | 0.418713 | 0.418963 | 4 |
| `long_60m_synthetic` | `cohere-2b-senko` | 0.433487 | 0.433549 | 1 |

Each extra edit corresponds to one unassigned speech character. Speaker mappings stayed the same in these three comparisons. This audit used saved predictions and provides no new inference timings.

## Repetition guard (opt-in)

The tables above were produced with the guard off. Three chunks in two slices contain decoder repetition, of three different kinds. In `long_60m_synthetic`, one 31.7 s chunk of the 2B run repeated a single character 637 times after the decoder used its whole 1024-token budget, and the alignment fallback then spread the text across the chunk. 827 of that run's 1,259 insertions fall inside this window. In `overlap_3m`, one 30.7 s chunk of the 2B run repeated a two-character phrase 42 times without exhausting the budget or needing the fallback. 65 of that run's 94 insertions fall inside this window; the run has 61 more insertions than the Nano run on the same slice (94 vs 33), and outside the window both have 29. The Nano run of `long_60m_synthetic` repeated a phrase 34 times in one 30.0 s chunk, also without exhausting the budget. [`scripts/attribute_errors.py`](experiments.md#opt-in-repetition-guard-for-the-mlx-and-cuda-cohere-backends) replays the scorer's edit path to locate such errors. It refuses to attribute anything when the replayed counts differ from the scorer.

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
- The signals read the recognized text, so a regularly patterned string such as a code read aloud can trigger a re-run. When the joined text still trips a repetition signal, the re-run changed nothing and the original chunk is kept and flagged. The guard is experimental and off by default. See [CUDA repetition guard](#cuda-repetition-guard-opt-in) below for NVIDIA L4 results.

## NVIDIA L4 CUDA benchmarks

The earlier P-003B and P-004 runs used Google Colab **NVIDIA L4** (`sm_89`, `22.03 GiB` VRAM, driver `580.82.07`, CUDA `12.9`) running Python `3.12.3`, PyTorch `2.8.0+cu129` (requested `bfloat16`), `transformers 5.28.0.dev0`, and `senko 0.1.0` (`device="cuda"`, `mer_cos=0.81`). Weights resolved from Hugging Face cache snapshots: `CohereLabs/cohere-transcribe-2.0` (`e7a14c47621a0b2f905fe22e42f601ac0e218201`) and `CohereLabs/cohere-transcribe-2.0-nano` (`d99838e261282b5198596c33d7a106ca66230ff0`). Note that `senko` on CUDA differs in version (`0.1.0` vs `0.2.2` CoreML on M4) and segmentation can vary across separate invocations.

### Unguarded L4 fast-mode baseline (`smoke_45s`, `short_4m`, `overlap_3m`)

P-003B used [revision `840bfc4`](https://github.com/OceanChang0406/meeting-asr-benchmark/commit/840bfc4d3e671f1b8a46a0135f299ad6988cf687), before CUDA guard and chunk micro-batching support. Each model loaded once per slice, ran one warmup and produced three measured predictions. All 18 predictions were rescored against the same manifest and scoring settings as M4. Within each group the text, segments and scores agreed across runs. Warm timings exclude loading, warmup and scoring. Peak Torch memory covers the measured runs.

ASR weights were on CUDA and Senko reported CUDA. Senko used CPU paths for feature extraction and clustering. Model revisions were inferred from single cache snapshots because the run summaries lacked the hashes. See the [baseline procedure and environment](experiments.md#p-003b-baseline).

| Slice | Backend | Warm Process s (mean, range) | Mean RTF | Peak Torch GiB | Speakers ref/out | CER | cpCER | DER ±0.25 s | DER strict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `smoke_45s` | `cohere-2b-cuda-senko` | 2.92 (2.89–2.94) | 0.0648 | 4.467 | 7/1 | 29.03% | 48.39% | 5.56% | 18.67% |
| `smoke_45s` | `cohere-nano-cuda-senko` | 1.52 (1.49–1.55) | 0.0337 | 1.303 | 7/1 | 45.16% | 54.84% | 5.56% | 18.46% |
| `short_4m` | `cohere-2b-cuda-senko` | 5.57 (5.24–6.01) | 0.0232 | 4.944 | 7/3 | 14.78% | 17.21% | 2.91% | 8.81% |
| `short_4m` | `cohere-nano-cuda-senko` | 3.48 (3.32–3.81) | 0.0145 | 1.779 | 7/3 | 19.84% | 21.15% | 2.12% | 8.04% |
| `overlap_3m` | `cohere-2b-cuda-senko` | 6.72 (6.63–6.81) | 0.0373 | 4.695 | 5/3 | 32.28% | 38.50% | 21.12% | 29.66% |
| `overlap_3m` | `cohere-nano-cuda-senko` | 6.09 (5.99–6.27) | 0.0339 | 1.529 | 5/3 | 37.94% | 69.30% | 32.88% | 40.61% |

### P-003B comparison with M4

Each pair below uses the same audio and reference with the guard off. The load and first inference columns apply to L4 only. Loading can include downloads. M4 used one run per configuration. Runtime, precision and Senko versions differ, so the differences cannot be attributed to hardware alone.

| Slice | Model | L4 load s | L4 first inference s | CER M4 → L4 | Insertions M4 → L4 | Longest phrase repeat M4 → L4 |
|---|---|---:|---:|---:|---:|---:|
| `smoke_45s` | Nano | 54.97 | 4.79 | — → 45.16% | — → 3 | — → 1 |
| `smoke_45s` | 2B | 39.33 | 6.28 | 29.03% → 29.03% | 3 → 3 | 2 → 2 |
| `short_4m` | Nano | 6.91 | 6.52 | 19.94% → 19.84% | 14 → 15 | 2 → 2 |
| `short_4m` | 2B | 8.24 | 8.50 | 14.98% → 14.78% | 14 → 14 | 2 → 2 |
| `overlap_3m` | Nano | 7.06 | 9.14 | 30.61% → 37.94% | 33 → 29 | 3 → 59 |
| `overlap_3m` | 2B | 7.92 | 9.95 | 32.28% → 32.28% | 94 → 100 | 42 → 42 |

A dash marks an unmeasured M4 configuration. Insertions count edits across the entire clip. The repeat count is the longest consecutive run of a phrase in the normalized transcript, computed with [`signal_text` and `longest_phrase_repeat`](../src/asr/cohere_guard.py).

- On `smoke_45s`, both L4 models returned one speaker against seven in the reference despite a collared DER of 5.56%.
- On `overlap_3m`, 2B made 348 edits over 1,078 reference characters on both systems. The same two-character phrase repeated 42 times on each, but the mix of errors differed. Nano made fewer insertions on L4 while substitutions rose from 145 to 268. Its longest repeat reached 59 and its cpCER rose from 35.06% to 69.30%.
- These observations do not establish a root cause or assign individual edits to a repeated phrase. The baseline measured neither guard effectiveness nor long-recording reliability.

### CUDA repetition guard (opt-in)

The guard-off values come from P-003B. Separate, later runs used `--cohere-guard` on L4 (`overlap_3m`: 3 warm runs; `short_4m`: 1 warm run control). `Guard s (mean)` is the mean of `cohere_guard.seconds.guard_total` across the measured runs (excluding warmup) and is already included in `Warm Process s` / `asr_seconds` (not additive):

| Slice | Backend | Warm Process s (mean) | Peak Torch GiB | Guard Trigger / Adopt | Guard s (mean) | CER off → on | cpCER off → on | DER ±0.25 s off → on |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `overlap_3m` | `cohere-2b-cuda-senko` | 10.07 | 4.695 | `1 / 1` (chunk 1) | 3.34 | `32.28% → 26.35%` | `38.50% → 32.00%` | `21.12% → 21.73%` |
| `overlap_3m` | `cohere-nano-cuda-senko` | 9.48 | 1.529 | `1 / 0` (reverted) | 3.48 | `37.94% → 37.94%` | `69.30% → 43.51%` | `32.88% → 20.74%` |
| `short_4m` | `cohere-2b-cuda-senko` | 5.00 | 4.944 | `0 / 0` | 0.02 | `14.78% → 14.78%` | `17.21% → 17.21%` | `2.91% → 2.91%` |
| `short_4m` | `cohere-nano-cuda-senko` | 3.98 | 1.779 | `0 / 0` | 0.02 | `19.84% → 19.84%` | `21.15% → 21.15%` | `2.12% → 2.12%` |

- For **2B** on `overlap_3m`, splitting chunk 1 (`42` phrase repeats) reduced total insertions from `100` to `37`, edits from `348` to `284` (`-5.93 pp` CER, `-6.50 pp` cpCER), and max phrase repeats from `42` to `2`. Per-run `guard_total` values were `3.3343`, `3.3571`, and `3.3251 s` (mean `3.3388 s`, reported as `3.34 s`; the earlier summary reported only run 3, `3.33 s`).
- For **Nano** on `overlap_3m`, the left half still repeated (`50` repeats), so the guard reverted cleanly and kept the original text (`1,219` chars identical); the `cpCER`/`DER` shift (`69.30% → 43.51%`, `32.88% → 20.74%`) coincided with different diarization across separate Colab runs (`missed_speech_sec` `46.57 s` vs `28.94 s`). Per-run `guard_total` values were `3.4575`, `3.4602`, and `3.5364 s` (mean `3.4847 s`, reported as `3.48 s`; the earlier summary reported only run 3, `3.54 s`).
- On low-overlap `short_4m`, neither model triggered any re-run, overhead stayed under `0.02 s`, and scores matched identically.
- **Historical provenance note**: Those later L4 guard and micro-batch runs executed from an unpacked `840bfc4` bundle with local patches applied; their summaries therefore still recorded `git_commit = 840bfc4` and `git_dirty = false`, and the `medium_25m` 2B full-batch vs micro-batch summaries shared the same `config_sha256` because `max_chunks_per_batch` and `cuda_dtype` were not yet recorded in `effective_config`. Starting with the current revision, deploy bundles embed a deterministic `bundle_content_sha256` verified on startup, and CUDA runs record both `max_chunks_per_batch` and `cuda_dtype` in `effective_config` (plus observed parameter dtypes under `provenance.observed_model_dtypes`).

### Natural long meeting (`medium_25m` · 1,500 s · 46 chunks · `--cohere-guard`)

One warm measured run after one warmup pass (`0` guard triggers; `0.11 s` guard overhead):

| Backend | Batch Limit | Warm Process s | RTF | Peak Torch GiB (`nvidia-smi` Max) | Speakers ref/out | CER | cpCER | DER ±0.25 s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cohere-nano-cuda-senko` | Full (`46`) | 15.40 | 0.0103 | 5.879 (`8.549`) | 7/6 | 25.52% | 32.21% | 8.21% |
| `cohere-2b-cuda-senko` | Full (`46`) | 20.62 | 0.0137 | 9.043 (`11.680`) | 7/6 | 20.60% | 28.19% | 8.54% |
| `cohere-2b-cuda-senko` | `micro-batch 16` | 26.57 | 0.0177 | **5.805** (`6.898`) | 7/6 | 20.62% | 28.18% | 8.54% |

Limiting CUDA chunk batches to `DEFAULT_CUDA_CHUNK_BATCH_SIZE = 16` cut 2B peak Torch VRAM by **`35.8%`** (`9.043` to `5.805 GiB`) and `nvidia-smi` max VRAM from `11.680` to `6.898 GiB`, with comparable accuracy and DER.

### Synthetic L4 stress test (`long_60m_synthetic` · 3,600 s · 111 chunks · `--cohere-guard`, `warmup=0`)

Diagnostics only (`stress_test_only`); do not pool with natural meeting accuracy.

| Backend | Batch Limit | Process s | RTF | Peak Torch GiB (`nvidia-smi` Max) | Guard Adopt (Cost) | Diagnostic CER / cpCER / DER ±0.25 s |
|---|---|---:|---:|---:|---|---|
| Nano / 2B | Full (`111`) | ❌ Failed (15.5s / 16.9s) | — | — | `F.conv2d` failed `canUse32BitIndexMath` | — |
| `cohere-nano-cuda-senko` | `micro-batch 16` | 123.81 (ASR 24.89s, Senko 97.69s) | 0.0344 | 2.642 (`3.758`) | Chunk 97 (`35` phrase repeats) adopted (`2.03 s`) | `22.64% / 41.24% / 16.84%` |
| `cohere-2b-cuda-senko` | `micro-batch 16` | **73.18** (ASR 48.36s, Senko 23.58s) | **0.0203** | **5.806** (`6.090`) | Chunk 98 (`407` char / `203` phrase repeats, `506` tok) adopted (`3.64 s`) | `18.26% / 37.76% / 16.81%` |

Without chunk micro-batching, pushing all `111` chunks into Cohere's convolutional subsampler at once exceeded 32-bit cuDNN index math (`Expected canUse32BitIndexMath...`) on both models. With `max_chunks_per_batch=16`, 2B finished 60 minutes in `73.18 s` (`49.2×` real time) at flat `5.806 GiB` Torch VRAM while catching and fixing a 407-char repetition loop in chunk 98.

## P-006B L4 regression

The [clean CUDA build](https://github.com/OceanChang0406/meeting-asr-benchmark/commit/4a8fa339ef08b16c49ae233b21ed703930dfa94e) completed **10/10 groups** on five AISHELL-4 slices. All 22 measured predictions matched independent local rescoring. Eight warmups are excluded. These are repeated measurements of the same audio, not independent meetings. The [runtime and network settings](experiments.md#p-006b-runtime) differ from the earlier runs and the offline recipe.

### Recognition and speaker attribution

Both models use Transformers and Senko. Batch is the maximum chunks per ASR call. Speakers are reference/output counts. Scores and insertion counts were constant within each group and are shown per measurement. The last column sums triggered/adopted/reverted chunks across measured runs. The synthetic hour is a stress test only.

| Slice | Model | Guard/batch | Speakers | CER | Insertions | cpCER | DER ±0.25 s | DER 0 s | Guard totals |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| smoke_45s | Nano | OFF/16 | 7/1 | 45.16% | 3 | 54.84% | 5.56% | 18.46% | — |
| smoke_45s | 2B | OFF/16 | 7/1 | 29.03% | 3 | 48.39% | 5.56% | 18.67% | — |
| overlap_3m | 2B | OFF/16 | 5/3 | 32.28% | 100 | 38.50% | 21.12% | 29.52% | — |
| overlap_3m | 2B | ON/16 | 5/3 | 26.35% | 37 | 32.00% | 21.73% | 29.90% | 3/3/0 |
| overlap_3m | Nano | ON/16 | 5/3 | 37.94% | 29 | 43.41% | 20.74% | 28.94% | 3/0/3 |
| short_4m | 2B | ON/16 | 7/2 | 14.78% | 14 | 24.29% | 7.45% | 13.27% | 0/0/0 |
| medium_25m | 2B | ON/46 | 7/6 | 20.60% | 209 | 28.19% | 8.54% | 14.78% | 0/0/0 |
| medium_25m | 2B | ON/16 | 7/6 | 20.62% | 209 | 28.18% | 8.54% | 14.78% | 0/0/0 |
| long_60m_synthetic | Nano | ON/16 | 12/10 | 22.64% | 425 | 41.22% | 16.82% | 23.38% | 1/1/0 |
| long_60m_synthetic | 2B | ON/16 | 12/10 | 18.26% | 451 | 37.76% | 16.81% | 23.34% | 1/1/0 |

### Processing time and memory

W/M counts warmups and measurements. Load is `model_load_seconds` once per group. Processing shows mean seconds [min-max] excluding model load and external scoring. RTF is processing time divided by audio duration. ASR, Senko and guard times are means in seconds. Guard work is already included in processing. Peaks are PyTorch allocated memory and sampled device usage from `nvidia-smi`, in GiB.

| Slice | Model | Guard/batch | W/M | Load s | Processing s | RTF | ASR/Senko s | Guard s | Torch/device GiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| smoke_45s | Nano | OFF/16 | 1/1 | 12.85 | 1.61 | 0.0357 | 1.37/0.23 | — | 1.238/1.504 |
| smoke_45s | 2B | OFF/16 | 1/1 | 14.44 | 3.13 | 0.0695 | 2.93/0.20 | — | 4.402/4.688 |
| overlap_3m | 2B | OFF/16 | 1/3 | 14.19 | 7.05 [6.87-7.34] | 0.0392 | 6.21/0.83 | — | 4.695/5.098 |
| overlap_3m | 2B | ON/16 | 1/3 | 14.30 | 10.50 [10.26-10.97] | 0.0583 | 9.56/0.92 | 3.44 | 4.695/5.098 |
| overlap_3m | Nano | ON/16 | 1/3 | 12.96 | 10.01 [9.79-10.34] | 0.0556 | 9.14/0.85 | 3.66 | 1.529/1.930 |
| short_4m | 2B | ON/16 | 1/3 | 14.22 | 5.35 [5.11-5.70] | 0.0223 | 4.31/1.04 | 0.02 | 4.944/5.771 |
| medium_25m | 2B | ON/46 | 1/3 | 14.21 | 16.97 [16.76-17.26] | 0.0113 | 10.42/6.46 | 0.12 | 9.043/11.861 |
| medium_25m | 2B | ON/16 | 1/3 | 14.22 | 22.96 [22.94-22.99] | 0.0153 | 16.57/6.31 | 0.12 | 5.805/7.084 |
| long_60m_synthetic | Nano | ON/16 | 0/1 | 13.01 | 45.47 | 0.0126 | 26.78/18.16 | 2.19 | 2.642/3.771 |
| long_60m_synthetic | 2B | ON/16 | 0/1 | 14.29 | 69.94 | 0.0194 | 50.89/18.44 | 3.91 | 5.806/6.102 |

### What changed on these slices

- **3 min, high overlap.** With the guard, 2B cut CER by 5.93 percentage points and insertions from 100 to 37. It took 3.45 s longer on average and DER with a 0.25 s collar rose by 0.61 points. Nano reverted all three retries. There was no matching Nano OFF group in this round.
- **4 min.** Compared with the earlier guarded 2B run, CER stayed at 14.78%, but output speakers fell from three to two, cpCER rose from 17.21% to 24.29% and collared DER from 2.91% to 7.45%. No retry fired. The comparison does not isolate the cause.
- **25 min.** Reducing the 2B batch cap from 46 to 16 saved 35.8% of peak Torch memory at the cost of about 35% longer processing. CER differed by 0.02 percentage points. Neither setting triggered a retry.
- **60 min, synthetic.** Senko took 18.16 s for Nano and 18.44 s for 2B. The earlier large timing gap did not recur. With one measurement each and no warmup, its cause and run-to-run variance remain unknown.

## Verification Status Across Targets

The `scripts/transcribe_meeting.py` checks cover offline import, s2tw display, review on 127.0.0.1 and TXT, Markdown, SRT and JSON export. The full count requires ffmpeg for two decoder tests. Benchmark scores use the original predictions.

| Target / Suite | Verified | Not Yet Executed |
|---|---|---|
| Full offline unit & mock suite (13 modules) | **305/305 Pass** (repo root & `/tmp`) | — |
| Cohere repetition guard (`--cohere-guard`, opt-in) | **13 paired M4 runs** + **L4 `overlap_3m`, `short_4m`, `medium_25m`, `long_60m_synthetic`** | — |
| `AISHELL-4` 5-slice checksums (`manifest.json`) | **10/10 SHA-256 Verified**; the L4 rebuild reproduced the published manifest for all five slices | — |
| CUDA Transformers (`cohere-*-cuda-senko`) on **NVIDIA L4** | **5 AISHELL-4 slices verified on live L4** (`18` unguarded runs across 3 short slices + `--cohere-guard` & `micro-batch 16` runs through `60m`) plus [10 P-006B groups](#p-006b-l4-regression) | Multi-run warm stats on `60m`; GPUTW RTX 3090 / RTX 5090 hardware runs |
| `vLLM` HTTP (`cohere-2b-vllm-senko`) & concurrency harness | Mock & shell-syntax verified (`gpu_benchmark.py` concurrency & `start_vllm_cohere.sh`) | Live `vLLM` server & GPU concurrency sweep |
| `deploy/cuda/Dockerfile` isolation & bundle contexts | **Context COPY, `.dockerignore` & tar audit verified** | Live `docker build` (requires Docker daemon) |
| `.github/workflows/ci.yml` | [View CI runs and results](https://github.com/OceanChang0406/meeting-asr-benchmark/actions/workflows/ci.yml) | — |

## Public Benchmark Data Policy

- Only approved anonymous aggregates may be published for private evaluations. Keep recordings, reference text, predictions, identifiers and per-record results private.
- Synthetic `long_60m_synthetic` (`AISHELL-4`) is explicitly tagged `stress_test_only` and must not be aggregated with natural multi-speaker accuracy metrics.

## Native MLX validation

[Smoke commands](experiments.md#native-mlx) ran on M4. Both 45 s outputs matched the archived predictions after conversion. The table uses saved inference from five inputs per backend, including that same smoke input. These are offline scoring checks, not new long-file speed measurements. Qwen has no speaker labels. MOSS cpCER reflects joint transcription and speaker attribution.

| AISHELL-4 | MOSS CER | MOSS cpCER | MOSS DER ±0.25 s | Qwen CER |
|---|---:|---:|---:|---:|
| 45 s | 27.42% | 30.65% | 2.00% | 23.12% |
| 4 min | 9.11% | 9.11% | 0.98% | 10.22% |
| 3 min overlap | 27.64% | 13.64% | 7.12% | 24.30% |
| 25 min | 16.96% | 17.09% | 1.84% | 17.76% |
| 60 min synthetic | 15.88% | 16.03% | 4.39% | 16.29% |

At 25 minutes, clipping one MOSS end by 10 ms changed strict DER from 6.1016% to 6.1009%. Historical tables remain frozen. Overlapping speech can change the order of words in flattened CER. These inputs do not establish performance on Taiwanese meetings or natural hour-long recordings.

The 45 s Metal runs preceded the stricter output checks. CPU replay validated both saved Metal outputs and all ten archived outputs with the revised adapter. No new inference is counted for this validation.

## Offline comparison studies

### Speaker comparison

Apple M4, three manually checked Mandarin excerpts from two meetings. This small development sample is neither blind nor representative. Both diarizers estimated counts using the same audio. Cohere 2B words and times were fixed. Senko used merged intervals for scoring and assignment. Community-1 used standard diarization for scoring and exclusive intervals for assignment.

| Pipeline | DER (±0.25 s) | cpCER edits / 1,502 characters | cpCER |
|---|---:|---:|---:|
| Cohere + Senko (Core ML) | 7.36% | 332 | 22.10% |
| Cohere + pyannote Community-1 (MPS) | 27.00% | 662 | 44.07% |
| MOSS, separate end-to-end baseline | 15.19% | 377 | 25.10% |

Each excerpt was matched independently. DER pools 220.58 reference speaker seconds using original intervals before the optional endpoint clipping sensitivity check. cpCER uses the same Chinese character conversion on both sides. MOSS changes both text and speaker predictions. These figures do not establish a routing rule for longer meetings.

A separate assignment audit examined responses lasting at most one second after a speaker change, with a single reference speaker at the midpoint. For each diarizer, 11 of 39 responses overlapped an interval from the mapped speaker. This measures interval availability, not correct word assignment. Senko had 28 local gaps. Community-1 had 18 missing whole-clip matches and 10 local gaps. One excerpt contributed 36 responses. [Overlap counts](experiments.md#speaker-overlap-counts) describe label intersections, a different unit.

Whole-meeting enrollment and reference-assisted experiments with CAMPPlus, ECAPA-TDNN and WeSpeaker explored identity errors. Human-selected enrollment and oracle boundaries are diagnostic conditions, unavailable during automatic transcription. Compare enrollment durations only within a fixed query set because the public enrollment cohorts share queries. In a separate whole-meeting replay cropped to the checked regions, replacing both the speaker identities and boundaries with reference annotations reduced post-assignment cpCER from 341 to 281 edits out of 1,502 (22.70% to 18.71%). This changes two inputs together and still leaves word timing and recognition errors. In a segmented MOSS trial with 120-second cores and one second of overlap, no shared text anchor qualified at any of 13 boundaries across two clips. Longer overlaps remain untested in that trial. Keep whole-file generation as the comparison point and report token limits and alignment failures separately.

### Three-draft fusion

Each system takes a turn as main draft with the other two as peers. [A, F and G](experiments.md#offline-consensus-fusion) use the same normalized inputs. Counts are whole-draft character edit distances summed over clips. CER divides each count by the reference characters for that row. The three rows in a set reuse the same audio.

| Set | Main draft | Characters | A edits (CER) | F edits (CER) | G edits (CER) |
|---|---|---:|---:|---:|---:|
| Manually checked | Cohere 2B | 1,502 | 205 (13.65%) | 201 (13.38%) | 199 (13.25%) |
| Manually checked | Qwen3-ASR 1.7B | 1,502 | 274 (18.24%) | 258 (17.18%) | 262 (17.44%) |
| Manually checked | MOSS 0.9B | 1,502 | 296 (19.71%) | 283 (18.84%) | 284 (18.91%) |
| AISHELL-4 natural | Cohere 2B | 5,771 | 1,197 (20.74%) | 1,095 (18.97%) | 1,101 (19.08%) |
| AISHELL-4 natural | Qwen3-ASR 1.7B | 5,771 | 1,025 (17.76%) | 992 (17.19%) | 995 (17.24%) |
| AISHELL-4 natural | MOSS 0.9B | 5,771 | 979 (16.96%) | 1,011 (17.52%) | 970 (16.81%) |

The manual sample uses three excerpts with conversion to simplified Chinese on both sides. Cohere words were grouped by speaker using whole-meeting Senko intervals cropped to the scored regions. Qwen used a single text segment. MOSS used its own turns. The public sample uses only the natural 25-minute slice, avoiding shorter prefixes and synthetic repetition. G reduced every aggregate relative to A. On the manual set, F and G each regressed on 1/9 clip/draft pairs (+1 edit on the same pair). On the public slice, F regressed on 1/3 drafts (MOSS, +32 edits) and G on 0/3. F beat G in four of the six aggregate rows. The evaluation is exploratory. Reference-assisted upper bounds and separate acoustic localization experiments are excluded. These results do not establish a deployment default or speaker accuracy.

### Second-pass results

Keep [G](#three-draft-fusion) as the comparison point. None of the two-order judges or likelihood checks beat it on both sets. The Loyal 6GB single-order result at 35 characters illustrates the risk of choosing one prompt order. Manual errors fell from 745 to 743, then rose to 758 with the choices reversed. The original order also increased public errors to 3,076.

Entries are **edit counts summed over three drafts** of the same recordings. Lower is better. Read paired columns as 12 and 35 characters of context per side. The single values do not use those windows.

| Decision on equal-length edits | Manual | AISHELL-4 natural |
|---|---:|---:|
| G, accept all | 745 | 3,066 |
| Skip all | 767 | 3,130 |
| Qwen3-4B, both orders | 767 / 765 | 3,124 / 3,126 |
| Qwen3.5-2B 4-bit, both orders | 767 / 767 | 3,128 / 3,130 |
| Gemma 4 E2B 4-bit, both orders | 764 / 765 | 3,125 / 3,130 |
| Loyal 6GB, both orders | 755 / 757 | 3,101 / 3,106 |
| Loyal Puli 1.5 30B, both orders | 758 / 762 | 3,112 / 3,098 |
| Loyal 6GB, text likelihood | 750 / 753 | 3,092 / 3,083 |
| Loyal Puli 1.5 30B, text likelihood | 752 / 758 | 3,092 / 3,089 |
| Qwen3-ASR 1.7B, audio-conditioned likelihood | 752 | 3,087 |

The excluded development set had 934 edits under G and 938 with audio rescoring. It was used for diagnostics only.

Of 60 audio-conditioned reversals across the manual and public sets, 13 helped in isolation, 40 hurt and seven were neutral. The table recomputes complete drafts. A position can cost more than one edit. See [decision rules and limitations](experiments.md#second-pass-methods).

### Other offline engine trials

With the same Cohere 2B Q8-Q6 engine (ninehills), batching sped up the measured stage by 1.221× and 1.267× on the natural 25-minute slice and by 1.272× and 1.280× on the synthetic 60-minute stress test. Each pair lists project segmentation first and ninehills segmentation second. Timing started with known cuts and ended at token IDs. The largest absolute CER difference was 0.0347 percentage points. These single-run pairs exclude finding cuts and assembling text. They do not establish an end-to-end speed ranking.

The audio.cpp Cohere Nano and 2B runs both hit the token cap on the overlapping-speech slice. Exclude them from quality comparisons. For Qwen, re-encoding did not establish why decoding stopped. Missing stop signals remain unknown.

### TinyASR on Apple M4

In a single shared-machine run on the natural 25-minute slice, TinyASR took 22.78 seconds after loading (RTF 0.0152, peak child RSS 281.8 MiB) at 27.50% CER. The text-only result gives no speaker score. Compare the [native MLX measurements](#native-mlx-validation) separately. Runtime conditions and output capabilities differ.

Adding the separate three-minute overlap slice yielded 6,849 reference characters and 96 keyword occurrences. The two shorter prefixes and synthetic stress recording are excluded. No prompt improved keyword retention.

| Prompt | Character edits | Keyword misses | Extra occurrences | Misses on eligible occurrences |
|---|---:|---:|---:|---:|
| None | 1,948 | 47 | 0 | See matched subsets below |
| Unrelated | 1,948 | 48 | 0 | No target coverage |
| Qwen-selected | 1,946 | 48 | 0 | 13/37 |
| Reference-selected | 1,946 | 48 | 0 | 11/32 |

Without prompts the same eligible subsets also missed 13/37 and 11/32 respectively. The extra miss was outside coverage. Zero extra keyword occurrences does not rule out other insertions. See [keyword and replay methods](experiments.md#tinyasr-methods).
