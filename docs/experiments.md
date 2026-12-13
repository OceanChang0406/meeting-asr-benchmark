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

## 1. Separating Cold Model Load from Warm Inference

`scripts/gpu_benchmark.py` isolates initialization from steady-state serving throughput:
1. **Stage 1 (`load()`)**: loads ASR and diarizer models once and records `cold_start.model_load_seconds`.
2. **Stage 2 (`warmup_runs`)**: executes warmup inference passes (recording `first_inference_processing_seconds`) to exclude CUDA JIT/allocator warmup from measured runs.
3. **Stage 3 (`measure_runs`)**: resets CUDA peak memory stats, starts `GpuTelemetryMonitor` (`nvidia-smi` polling), and measures warm latency statistics (`min/mean/p50/p95/p99/max`), `rtf`, and peak VRAM.

## 2. ASR-Only vs. Serialized End-to-End Concurrency Baseline

`run_concurrency_sweep()` distinguishes server ASR scaling from whole-pipeline scheduling:
- **`asr-only`**: concurrent clients post WAV uploads directly to vLLM's OpenAI `/v1/audio/transcriptions` endpoint (`diarization_workers=0`, `diarization_serialized=False`).
- **`end-to-end` (Single Diarization Worker Baseline)**: concurrent clients execute vLLM HTTP ASR in parallel, then acquire a shared `diar_lock` around Senko diarization (`diarization_workers=1`, `diarization_serialized=True`), separately reporting `queue_wait_seconds`, `asr_seconds`, `diarization_queue_seconds`, `diarization_seconds`, `alignment_seconds`, `service_seconds`, and `total_seconds`.

## 3. Fail-Fast Hardware & Provenance Guards

- **GPU Gate (`--require-cuda`)**: `deploy/cuda/check_env.py --require-cuda` is invoked before downloading datasets or models in Colab L4 Step 2 and by default (`REQUIRE_CUDA=1`) in `deploy/cuda/run_gputw_benchmark.sh`, ensuring diagnostic JSON (`env_check.json`) is saved even when halting on missing CUDA.
- **Provenance Separation**: Runtime weights revisions (`model_revisions`, e.g. Transformers `_commit_hash` or `null` when hidden behind HTTP APIs) are stored separately from the software `backend` identifier, paired with `audio_sha256`, normalized `effective_config`, `config_sha256`, and verified repo commit / `.bundle_version.json` metadata.
