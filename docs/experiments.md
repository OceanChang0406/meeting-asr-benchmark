# Experimental Design & CUDA Concurrency Protocol (Milestone 4)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## Apple M4 evaluation

The [15 reported runs](benchmarks.md) use [M4 defaults](../configs/m4_default.yaml) and the [AISHELL-4 manifest](../data/public/aishell4/manifest.json). Each invocation starts a new process. The CUDA warmup protocol below applies only to the GPU harness.

| Component | Recorded configuration |
|---|---|
| MLX Audio | `0.6.10` |
| Cohere 2B | `mlx-community/cohere-transcribe-2.0-6bit` @ `5084d9c8cb806833dbd92568fb333dfb12a4c49a`, clean |
| Cohere Nano | `mlx-community/cohere-transcribe-2.0-nano-6bit` @ `bcfe9cf6e6e81ee292267957db51aca8709ed5f6`, clean |
| VibeVoice | `mlx-community/VibeVoice-ASR-4bit` @ `a1a15cb6c7b70f76b588af7e12f6fab34d5ab654` |
| Senko | `0.2.2`, CoreML, merged segments, `mer_cos=0.81` |
| pyannote | `pyannote-audio==4.2.0`, community-1 on MPS. The recorded version identifies the package. The weight revision is unavailable. |
| Hybrid | 2B + Senko, pyannote segmentation, VibeVoice reruns capped at 25% of input duration |

After [environment and data preparation](../README.md), run this Bash block from the repository root with models cached locally. For initial downloads, obtain gated model access and add `--allow-online` to the benchmark command. Compare resolved model revisions with the table above before comparing runs. Keep the temporary directory local because it contains transcripts.

```bash
set -e
out="$(mktemp -d)"
echo "$out"
data=data/public/aishell4
for slice in smoke_45s short_4m overlap_3m medium_25m long_60m_synthetic; do
  models=(cohere-2b-senko)
  if [[ "$slice" != smoke_45s ]]; then
    models+=(cohere-nano-senko)
  fi
  if [[ "$slice" == short_4m || "$slice" == overlap_3m ]]; then
    models+=(cohere-2b-pyannote vibevoice hybrid-cohere-vibevoice)
  fi
  for model in "${models[@]}"; do
    pred="$out/${slice}_${model}.json"
    .venv/bin/python scripts/benchmark.py --config configs/m4_default.yaml \
      "$model" "$data/audio/$slice.wav" "$pred"
    .venv/bin/python scripts/score.py "$data/gt/${slice}_gt.json" "$pred" \
      --collar 0.25 --out "$out/${slice}_${model}.score.json"
  done
done
```

### Opt-in repetition guard for the MLX Cohere backends

mlx-audio decodes each chunk of at most 35 seconds greedily with a 1024-token budget. On rare chunks the decoder falls into a repetition loop: one character until the budget is exhausted, or a short phrase many times in a row. An exhausted budget and the CTC fallback do not always occur together: only the single-character case needed the fallback. `--cohere-guard` re-runs only such chunks, with the same model and decode settings, as two sample-exact halves that together cover the chunk. A chunk is replaced only when both halves and the joined result pass every check: the words carry the ASR text, the timestamps stay inside the window, neither half nor the joined text shows a strong repetition or two auxiliary signals, and the window stayed within its time budget. Otherwise the original chunk is kept and flagged for review. Nothing is truncated or deleted.

```bash
# Paired run with the guard on (the control run is the same command without --cohere-guard)
.venv/bin/python scripts/benchmark.py --config configs/m4_default.yaml \
  cohere-2b-senko "$data/audio/overlap_3m.wav" "$out/overlap_3m_guard.json" --cohere-guard

# Attribute the scorer's edits to time regions. Prints counts only and refuses to run
# when its replay of the edit path disagrees with the scorer. The whole-file row does not
# depend on the bin width; the estimated chunk count needs --audio and is unknown without it.
.venv/bin/python scripts/attribute_errors.py "$data/gt/overlap_3m_gt.json" \
  "$out/overlap_3m_cohere-2b-senko.json" --audio "$data/audio/overlap_3m.wav" --window 33 63.7
```

| Setting | Default | Signal or limit |
|---|---:|---|
| `--cohere-guard-max-same-char` | 10 | Strong: longest run of one character in a chunk |
| `--cohere-guard-max-phrase-repeat` | 5 | Strong: back-to-back repeats of a 2–8 character phrase |
| Token budget reached | — | Strong: the chunk ended without EOS (read from the decoder, unknown if unobservable) |
| `--cohere-guard-max-chars-per-second` | 12 | Auxiliary: characters per second of chunk audio |
| CTC capacity fallback | — | Auxiliary: the chunk needed the alignment fallback. For a re-run it is the half itself, and for the joined window either half |
| `--cohere-guard-max-rerun-windows` | 4 | Budget: windows re-run per file |
| `--cohere-guard-max-rerun-ratio` | 0.25 | Budget: re-run audio relative to the input, never below one full chunk |
| `--cohere-guard-rerun-timeout-seconds` | 60 | Cooperative timeout per window |

One strong signal, or two auxiliary signals together, schedules a re-run. Every limit is also accepted as a `cohere_guard_*` key in the YAML config; explicit CLI flags win. With the guard on, the output JSON gains a `cohere_guard` report with the effective limits, per-chunk signals and the counts of candidate, triggered, re-run, adopted, reverted, budget-skipped and review-flagged windows. The report holds counts and time ranges, never transcript text.

Timing: `processing_seconds` is the sum of ASR, diarization and alignment seconds, and `rtf` divides it by the audio seconds. With the guard on, `asr_seconds` contains the whole guard stage once: the sub-inferences (`seconds.rerun_*`) and the rest of the stage (`seconds.guard_overhead`: re-reading the audio, scanning the chunks, validating and splicing). `seconds.guard_total` is their sum and is not added on top. Model loading stays in `setup_seconds`. [Results](benchmarks.md#repetition-guard-opt-in).

## 1. Separating Cold Model Load from Warm Inference

`scripts/gpu_benchmark.py` isolates initialization from steady-state serving throughput:
1. **Stage 1 (`load()`)**: loads ASR and diarizer models once and records `cold_start.model_load_seconds`.
2. **Stage 2 (`warmup_runs`)**: executes warmup inference passes (recording `first_inference_processing_seconds`) to exclude CUDA JIT/allocator warmup from measured runs.
3. **Stage 3 (`measure_runs`)**: resets CUDA peak memory stats, starts `GpuTelemetryMonitor` (`nvidia-smi` polling), and measures warm latency statistics (`min/mean/p50/p95/p99/max`), `rtf`, and peak VRAM. `warm_inference.per_run` keeps each measured run's processing seconds and `rtf`; `--save-predictions` also writes every measured run in the prediction format `scripts/score.py` accepts, so all runs can be scored, not only the last one. `resources.peak_vram_source` names the source of the peak VRAM figure.

## 2. ASR-Only vs. Serialized End-to-End Concurrency Baseline

`run_concurrency_sweep()` distinguishes server ASR scaling from whole-pipeline scheduling:
- **`asr-only`**: concurrent clients post WAV uploads directly to vLLM's OpenAI `/v1/audio/transcriptions` endpoint (`diarization_workers=0`, `diarization_serialized=False`).
- **`end-to-end` (Single Diarization Worker Baseline)**: concurrent clients execute vLLM HTTP ASR in parallel, then acquire a shared `diar_lock` around Senko diarization (`diarization_workers=1`, `diarization_serialized=True`), separately reporting `queue_wait_seconds`, `asr_seconds`, `diarization_queue_seconds`, `diarization_seconds`, `alignment_seconds`, `service_seconds`, and `total_seconds`.

## 3. Fail-Fast Hardware & Provenance Guards

- **GPU Gate (`--require-cuda`)**: `deploy/cuda/check_env.py --require-cuda` is invoked before downloading datasets or models in Colab L4 Steps 2, 3 and 4 and by default (`REQUIRE_CUDA=1`) in `deploy/cuda/run_gputw_benchmark.sh`, ensuring diagnostic JSON (`env_check.json`) is saved even when halting on missing CUDA. `--require-gpu "NVIDIA L4"` adds the GPU model: CUDA being available on another card also stops the run.
- **On-GPU Check**: `scripts/gpu_benchmark.py` refuses to run a `cohere-*-cuda-senko` backend when an ASR weight sits outside CUDA or Senko does not run on CUDA, whatever device was requested or reported. The check runs right after loading, before the warmup, and leaves no summary.
- **Data Gate**: `scripts/prepare_aishell4.py --verify-only` compares the slices on disk with the digests, durations and pairing in the published manifest. The Colab notebook rebuilds the slices and runs this check in Step 3; Step 4 repeats it against the manifest shipped in the bundle before any group is skipped or run, and never downloads.
- **Provenance Separation**: Runtime weights revisions (`model_revisions`, e.g. Transformers `_commit_hash` or `null` when hidden behind HTTP APIs) are stored separately from the software `backend` identifier, paired with `audio_sha256`, normalized `effective_config`, `config_sha256`, and verified repo commit / `.bundle_version.json` metadata.
