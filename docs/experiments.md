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

### Offline M4 baseline audit

Run this from the repository root after the M4 loop above. Keep its `out` variable or set it to the directory containing your saved benchmark JSON files. The [audit CLI](../scripts/audit_m4_baseline.py) uses the local WAV and GT files listed in the manifest. It runs on CPU without loading a model.

```bash
: "${out:?Set out to your M4 prediction directory}"
audit="$(mktemp -d)"
.venv/bin/python -B scripts/audit_m4_baseline.py all \
  --manifest data/public/aishell4/manifest.json --data-root . \
  --results-dir "$out" --out-dir "$audit" --write-sha256sums
(cd "$audit" && shasum -a 256 -c SHA256SUMS.txt)
```

Use a new or empty output directory each time. The CLI rejects a symlink as the output directory and requires a finite, nonnegative DER collar. Check `a01_inventory.md` for missing or invalid inputs before interpreting `a02_rescore.md`. The audit scans the top level of the results directory and compares eligible adjacent `*.score.json` files with new scores. See [scoring caveats](benchmarks.md#reading-the-results) before interpreting changes in cpCER. The speaker report (`a04_speakers.md`) defaults to `cohere-2b-senko` and groups speakers by their total reference speech time in each clip. The reuse metadata (`a06_reuse_metadata.json`) describes the inputs. Keep reports local because they can include paths and speaker labels.

For a smoke check, add `--slices smoke_45s` to the Python command. For paired Guard results, add `--off-dir "$off" --on-batch "primary=$on"` after setting `off` and `on` to separate prediction directories. Use `--confirm-batch "repeat=$repeat"` for a confirmation run. Give each batch a unique label, ignoring case. The optional `a03_guard.md` distinguishes confirmations from independent pairs.

### Opt-in repetition guard for the MLX and CUDA Cohere backends

`mlx-audio` (max 35 s chunks, 1024-token budget) and Hugging Face Transformers CUDA (`max_length=512`, `DEFAULT_CUDA_CHUNK_BATCH_SIZE = 16` micro-batches) decode greedily per chunk. On rare chunks the decoder falls into a repetition loop: one character until the budget is exhausted, or a short phrase many times in a row. An exhausted budget and the CTC fallback do not always occur together. `--cohere-guard` (supported on both `scripts/benchmark.py` and `scripts/gpu_benchmark.py` for MLX and `cohere-*-cuda-senko` backends) re-runs only such chunks, with the same model and decode settings, as two sample-exact halves that together cover the chunk. A chunk is replaced only when both halves and the joined result pass every check: the words carry the ASR text, the timestamps stay inside the window, neither half nor the joined text shows a strong repetition or two auxiliary signals, and the window stayed within its time budget. Otherwise the original chunk is kept and flagged for review. Nothing is truncated or deleted.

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

## NVIDIA L4 CUDA evaluation

The [Colab L4 runs](benchmarks.md#nvidia-l4-cuda-benchmarks) use [CUDA defaults](../configs/cuda_default.yaml), `--senko-device cuda`, and the [AISHELL-4 manifest](../data/public/aishell4/manifest.json).

| Component | Earlier L4 configuration (P-003B and P-004) |
|---|---|
| GPU / Driver / CUDA | `NVIDIA L4` (`sm_89`, `22.03 GiB`), driver `580.82.07`, CUDA `12.9` |
| Python / PyTorch | Python `3.12.3`, `torch 2.8.0+cu129` (requested `bfloat16`), `accelerate 1.16.0` |
| `transformers` | `5.28.0.dev0` @ `142d60f16f83571a1704572afc3d257931da55d0` |
| Cohere 2B | `CohereLabs/cohere-transcribe-2.0` @ `e7a14c47621a0b2f905fe22e42f601ac0e218201`, clean |
| Cohere Nano | `CohereLabs/cohere-transcribe-2.0-nano` @ `d99838e261282b5198596c33d7a106ca66230ff0`, clean |
| Senko | `0.1.0` @ `1bcb09041bfa170b4a5a4b0af92f66eff76204d5`, CUDA, merged segments, `mer_cos=0.81` |

### P-003B baseline

For the historical baseline use [`840bfc4`](https://github.com/OceanChang0406/meeting-asr-benchmark/commit/840bfc4d3e671f1b8a46a0135f299ad6988cf687) and the three verified slices. That revision predates the CUDA guard, the 16-chunk batch limit and the cache-based revision lookup. The model IDs above came from the only snapshot for each model in the observed cache. The summaries recorded null revisions. Matching cache observations do not verify the weights loaded by each run.

The Colab install of `senko[nvidia]` failed on `cuml-cu12`. The measured Linux environment used a separate Python 3.12 environment with `senko[nvidia-windows]` at the commit above and `pyannote-audio==3.4.0`. This extra omitted RAPIDS and `kaldifeat`, leaving CPU paths for clustering and feature extraction. ASR parameters were on `cuda:0` and Senko reported `cuda`. The loader requested BF16. The summaries did not measure parameter dtype.

Run the following in Bash from the repository root with the GPU environment active and the public slices prepared. Use a new private output directory. Run one slice at a time, reviewing both models' scores and available resources before continuing. The launch shell set `HF_HUB_OFFLINE=1` for the last two slices. The historical YAML enabled online access and the runner cleared that variable. The current preset defaults to offline. The command below reproduces the historical access policy explicitly. Use `--no-allow-online` for cached weights only.

```bash
export MPLBACKEND=Agg DISABLE_KERNEL_MAPPING=1 USE_HUB_KERNELS=NO
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
results="$(mktemp -d)" || exit 1
printf 'Private results directory %s\n' "$results"
run_l4_slice() (
  set -euo pipefail
  slice="$1"
  data=data/public/aishell4
  python deploy/cuda/check_env.py --require-cuda --require-gpu "NVIDIA L4" --out "$results/env_check.json"
  python scripts/prepare_aishell4.py --verify-only --manifest "$data/manifest.json" \
    --slices smoke_45s short_4m overlap_3m
  for model in nano 2b; do
    group="$results/${model}-cuda-senko_${slice}"
    mkdir "$group"
    gt="$data/gt/${slice}_gt.json"
    python scripts/gpu_benchmark.py --allow-online --config configs/cuda_default.yaml \
      --backend "cohere-${model}-cuda-senko" --audio "$data/audio/$slice.wav" --gt "$gt" \
      --warmup-runs 1 --measure-runs 3 --save-predictions --out "$group/summary.json"
    python scripts/score.py "$gt" "$group"/summary.run{1,2,3}.json \
      --collar 0.25 --out "$group/score.json"
  done
)
run_l4_slice smoke_45s
```

After checking the smoke results, run `HF_HUB_OFFLINE=1 run_l4_slice short_4m`. After checking the four-minute results, run `HF_HUB_OFFLINE=1 run_l4_slice overlap_3m` in the same shell. Keep individual predictions, scores, logs and environment files private. Publish only [aggregate results](benchmarks.md#p-003b-comparison-with-m4).

### Later CUDA guard experiment

Use a revision with CUDA guard, bundle content fingerprinting, and `--max-chunks-per-batch` support (default `16`). Pre-populate the Hugging Face cache for `CohereLabs/cohere-transcribe-2.0` and `CohereLabs/cohere-transcribe-2.0-nano` before running offline with `--no-allow-online`, and run `scripts/prepare_aishell4.py --allow-online` once if the public slices are not yet on disk.

> **Historical provenance note**: The earlier L4 guard and micro-batch runs recorded in [docs/benchmarks.md](benchmarks.md#cuda-repetition-guard-opt-in) were executed from an unpacked `840bfc4` bundle with local patches applied, so their summaries still showed `git_commit = 840bfc4` and `git_dirty = false`. They also predated `max_chunks_per_batch` and `cuda_dtype` in `effective_config` (so `medium_25m` 2B full-batch and micro-batch shared the same `config_sha256`), and their `summary.cohere_guard` reflected the last measured run rather than the multi-run mean. On `long_60m_synthetic`, pushing all `111` chunks in a single full batch historically failed in `F.conv2d` (`canUse32BitIndexMath`); only the `micro-batch 16` command is included below.

```bash
set -euo pipefail
data=data/public/aishell4
out="$(mktemp -d)"
printf 'Isolated guard results directory: %s\n' "$out"

# Verify CUDA host and all five public AISHELL-4 slices against the published manifest
python deploy/cuda/check_env.py --require-cuda --require-gpu "NVIDIA L4" --out "$out/env_check.json"
python scripts/prepare_aishell4.py --verify-only --manifest "$data/manifest.json" \
  --slices smoke_45s short_4m overlap_3m medium_25m long_60m_synthetic

run_guard_case() {
  local tag="$1" backend="$2" slice="$3" warmup="$4" measure="$5" batch="$6"
  local dir="$out/$tag"
  local gt="$data/gt/${slice}_gt.json"
  mkdir -p "$dir"
  python scripts/gpu_benchmark.py --config configs/cuda_default.yaml \
    --backend "$backend" \
    --audio "$data/audio/$slice.wav" \
    --gt "$gt" \
    --senko-device cuda \
    --no-allow-online \
    --max-chunks-per-batch "$batch" \
    --warmup-runs "$warmup" \
    --measure-runs "$measure" \
    --save-predictions \
    --cohere-guard \
    --out "$dir/summary.json"
  local preds=("$dir"/summary.run*.json)
  python scripts/score.py "$gt" "${preds[@]}" --collar 0.25 --out "$dir/score.json"
}

# overlap_3m (1 warmup, 3 measured runs)
run_guard_case overlap_3m_nano_guard cohere-nano-cuda-senko overlap_3m 1 3 16
run_guard_case overlap_3m_2b_guard   cohere-2b-cuda-senko   overlap_3m 1 3 16

# short_4m control (1 warmup, 1 measured run)
run_guard_case short_4m_nano_guard cohere-nano-cuda-senko short_4m 1 1 16
run_guard_case short_4m_2b_guard   cohere-2b-cuda-senko   short_4m 1 1 16

# medium_25m (46 chunks): full-batch (46) for Nano and 2B, plus 2B micro-batch (16)
run_guard_case medium_25m_nano_full46 cohere-nano-cuda-senko medium_25m 1 1 46
run_guard_case medium_25m_2b_full46   cohere-2b-cuda-senko   medium_25m 1 1 46
run_guard_case medium_25m_2b_mb16     cohere-2b-cuda-senko   medium_25m 1 1 16

# long_60m_synthetic (111 chunks, stress_test_only): micro-batch 16 only (0 warmup, 1 measured run)
run_guard_case long_60m_nano_mb16 cohere-nano-cuda-senko long_60m_synthetic 0 1 16
run_guard_case long_60m_2b_mb16   cohere-2b-cuda-senko   long_60m_synthetic 0 1 16
```

`warm_inference.cohere_guard_seconds` summarizes `cohere_guard.seconds.guard_total` across measured runs only (excluding warmup) and is already included in `asr_seconds` / `processing_seconds`. `cohere_guard.representative_run` marks which run populated the detailed window records; `max_chunks_per_batch` and `cuda_dtype` are recorded in `provenance.effective_config`, and readable ASR weight dtypes appear under `provenance.observed_model_dtypes`.

### P-006B runtime

The [10-group regression](benchmarks.md#p-006b-l4-regression) used the unchanged `4a8fa33` bundle (content SHA-256 `6533bac6bb3cc5dd6e795f8133c13232d1e64deb785a9feffb7a1879902b1e55`). Use the P-006B matrix in the [segmented runbook](../deploy/cuda/README.md#segmented-execution-runbook) for the flags and repetition counts. Both synthetic groups used 0 warmups and 1 measurement.

| Component | Observed environment and limitations |
|---|---|
| Compute | Colab L4, `sm_89`, 22.03 GiB, driver `580.82.07`. Python `3.13.18`, PyTorch `2.8.0+cu128` (CUDA 12.8), torchvision `0.23.0+cu128`, torchaudio `2.8.0+cu128`, NumPy `2.4.6`, Accelerate `1.16.0`. Logs point to the system Python. Virtual environment isolation was unverified. |
| ASR | Same Transformers commit and Cohere Nano and 2B revisions as in the earlier table. ASR parameters on `cuda:0` included both `bfloat16` and `float32` with `bfloat16` requested. |
| Diarization | Same Senko commit, pyannote.audio `3.4.0`. Installing `senko[nvidia]` failed on `cuml-cu12`. Base Senko was installed instead. The package list included `cuml-cu13` and `libcuml-cu13` `26.6.0`. Whether Senko used cuML is unknown. Senko reported CUDA, which does not verify every stage ran on GPU. |
| Dependencies | The installer reported a conflict between `datasets 5.0.1` and `huggingface-hub 2.8.0`. TorchCodec `0.17.0+cu130` failed to load with an undefined symbol and was disabled. |

**Network and data.** Offline troubleshooting involved Transformers revisions `cf82933a` and `142d60f1`. Only the latter was used for the measured groups. Logs showed an `alignment_tokenizer` subfolder lookup falling back to the repository root, an `IndexError` and a cache lookup failure (`LocalEntryNotFoundError`). The logs do not establish a single root cause. For all ten groups an external shell wrapper used `run_guarded_group` and `score_guarded_runs` with the following changes to the reference procedure:

- Replace `--no-allow-online` with `--allow-online` in the P-006B invocation. Set `HF_HUB_OFFLINE=0`, `DISABLE_KERNEL_MAPPING=1` and `USE_HUB_KERNELS=NO`. The default offline procedure remains unverified end to end on L4.
- After upload timeouts on the 25-minute and synthetic 60-minute WAVs, the team rebuilt the slices from public AISHELL-4 with `scripts/prepare_aishell4.py --allow-online` and a separate manifest. All five WAV and reference pairs matched the published checksums.

Before and after the run, model refs, snapshot listings and weight checksums matched. These checks do not establish that no downloads occurred or that all tokenizer files were identical.

**Elapsed time and cost.** Streaming command output and stage snapshots replaced continuous monitoring. The recorded interval was 71 min 56 s, 31 min 56 s beyond the suggested 15 + 25 min budget. No extension was documented. The account balance decreased by 3.31 compute units over that interval, without job-level billing attribution. Each synthetic summary preceded its score file by about 5 min 40 s. These gaps are outside the processing times in the table.

## 1. Separating Cold Model Load from Warm Inference

`scripts/gpu_benchmark.py` isolates initialization from steady-state serving throughput:
1. **Stage 1 (`load()`)**: loads ASR and diarizer models once and records `cold_start.model_load_seconds`.
2. **Stage 2 (`warmup_runs`)**: executes warmup inference passes (recording `first_inference_processing_seconds`) to exclude CUDA JIT/allocator warmup from measured runs.
3. **Stage 3 (`measure_runs`)**: resets CUDA peak memory stats, starts `GpuTelemetryMonitor` (`nvidia-smi` polling), and measures warm latency statistics (`min/mean/p50/p95/p99/max`), `rtf`, and peak VRAM. `warm_inference.per_run` keeps each measured run's processing seconds and `rtf`; `--save-predictions` also writes every measured run in the prediction format `scripts/score.py` accepts, so all runs can be scored, not only the last one. `resources.peak_vram_source` names the source of the peak VRAM figure.

## 2. ASR-Only vs. Serialized End-to-End Concurrency Baseline

`run_concurrency_sweep()` distinguishes server ASR scaling from whole-pipeline scheduling (see [Server-Side Provenance Capture, Segmented Runbook & Cost Contract](../deploy/cuda/README.md#server-side-provenance-capture-a-02): `P-006B` is published under [P-006B runtime](#p-006b-runtime), while `P-006C` GPU execution has not been tested):
- **`asr-only`**: concurrent clients post WAV uploads directly to vLLM's OpenAI `/v1/audio/transcriptions` endpoint (`diarization_workers=0`, `diarization_serialized=False`).
- **`end-to-end` (Single Diarization Worker Baseline)**: concurrent clients execute vLLM HTTP ASR in parallel, then acquire a shared `diar_lock` around Senko diarization (`diarization_workers=1`, `diarization_serialized=True`), separately reporting `queue_wait_seconds`, `asr_seconds`, `diarization_queue_seconds`, `diarization_seconds`, `alignment_seconds`, `service_seconds`, and `total_seconds`.

## 3. Fail-Fast Hardware & Provenance Guards

- **GPU Gate (`--require-cuda`)**: `deploy/cuda/check_env.py --require-cuda` is invoked before downloading datasets or models in Colab L4 Steps 2, 3 and 4 and by default (`REQUIRE_CUDA=1`) in `deploy/cuda/run_gputw_benchmark.sh`, ensuring diagnostic JSON (`env_check.json`) is saved even when halting on missing CUDA. `--require-gpu "NVIDIA L4"` adds the GPU model: CUDA being available on another card also stops the run.
- **On-GPU Check**: `scripts/gpu_benchmark.py` refuses to run a `cohere-*-cuda-senko` backend when an ASR weight sits outside CUDA or Senko does not run on CUDA, whatever device was requested or reported. The check runs right after loading, before the warmup, and leaves no summary on failure. It does not check the device used by every internal Senko operation.
- **Data Gate**: `scripts/prepare_aishell4.py --verify-only` compares the slices on disk with the digests, durations and pairing in the published manifest. The Colab notebook rebuilds the slices and runs this check in Step 3; Step 4 repeats it against the manifest shipped in the bundle before any group is skipped or run; Step 5 calls `verify_slices()` on the deduplicated completed slices before scoring or packing anything. This data check stays offline, though the model loader can still download weights.
- **Provenance Separation**: Runtime weights revisions (`model_revisions`, read from `model.config._commit_hash` or resolved locally via `snapshot_download(..., local_files_only=True)` when `model.config._name_or_path` maps to a 40-char Hugging Face cache snapshot, or `null` when unavailable such as behind HTTP APIs) are stored separately from the software `backend` identifier, paired with `audio_sha256`, normalized `effective_config`, `config_sha256`, and verified repo commit / `.bundle_version.json` metadata.

## Native MLX

The bundled M4 preset uses verbatim for native MLX. Explicit clean mode is rejected for these backends. The worker timeout is the larger of 600 seconds and three times the input duration. Budget for reading local weight files to compute hashes.

These optional M4 backends use separate, preinstalled Python environments and local weights. The project lock does not install either runtime. Use Python 3.12, MLX 0.33.0 and the versions in [third-party notices](../THIRD_PARTY_NOTICES.md#native-mlx). Set MOSS_PY and QWEN_PY to trusted environment Python executables and MOSS_DIR and QWEN_DIR to the respective snapshot directories. Supply the interpreter directly on the CLI. Keep predictions private, including raw text.

```bash
set -eu
: "${MOSS_PY:?}" "${MOSS_DIR:?}" "${QWEN_PY:?}" "${QWEN_DIR:?}"
dir=$(mktemp -d)
echo "$dir"
wav=data/public/aishell4/audio/smoke_45s.wav
gt=data/public/aishell4/gt/smoke_45s_gt.json
.venv/bin/python scripts/benchmark.py moss-0.9b-mlx-8bit "$wav" "$dir/moss.json" --mlx-python "$MOSS_PY" --model-dir "$MOSS_DIR"
.venv/bin/python scripts/benchmark.py qwen3-asr-1.7b-mlx "$wav" "$dir/qwen.json" --mlx-python "$QWEN_PY" --model-dir "$QWEN_DIR"
.venv/bin/python scripts/score.py "$gt" "$dir/moss.json" "$dir/qwen.json" --out "$dir/scores.json"
```

Use 16 kHz mono PCM16 WAV, offline verbatim mode. MOSS uses greedy whole-file generation with a 32768-token ceiling. The adapter sorts by start then end and clips end overshoot up to 50 ms, counting changes. Larger overshoot, residual text and token exhaustion fail. Qwen uses Chinese FP16 without forced alignment. Its full-file CER is available with speaker metrics null and time windows disabled. Repetition checks scan normalized speech (lowercase alphanumerics after event and punctuation removal). A single character repeated more than 10 times consecutively (`max_char_run`) or a 2–8 character phrase repeated more than 5 times consecutively (`max_phrase_repeat`) sets `repetition_warning` without modifying the transcript. RTF uses inference time only. Worker RSS and MLX peak are distinct. The model fingerprint hashes sorted top-level JSON, TXT and safetensors filenames and contents. Interpreter startup, fingerprinting and loading are outside inference time.

Both native adapters require scorable speech after normalization. MOSS accepts word-like bracketed events alongside speech and rejects malformed control fields. Qwen requires nonempty chunks with finite, positive-length intervals covering the file in order. Boundaries tolerate 1 microsecond of rounding. Normalized concatenated chunk text must match the transcript. These checks apply before saving benchmark predictions. They do not establish word-level timing or detect every omission in speech recognition.

## Offline comparison methods

### Speaker overlap counts

The offline audit's `speakers` report adds `overlap_counts` to each slice and stage before one-to-one matching. For each reference label, count distinct prediction labels sharing positive time after merging each label's own intervals. Bin the label once under `per_reference` as `zero`, `one` or `multiple`. Reverse the roles for `per_prediction`. The bin totals equal the respective label counts. Touching endpoints contribute nothing. A missing stage has null counts. An empty prediction puts every reference label in zero.

Multiple matches can flag fragmentation or merging, but simultaneous speech and small timing errors also produce them. Inspect the [speaker comparison](benchmarks.md#speaker-comparison) alongside DER and cpCER. Keep label-level reports local.

### Offline consensus fusion

Run from the repository root with the offline test environment. Supply a list or tuple of normalized turn strings per system, in chronological order for exactly the same audio. Use `src.eval.metrics.normalize_eval_text` on each turn after any shared script conversion, and treat the reference identically when scoring. A text-only draft can supply one string in a list. Its internal turn boundaries are unknown.

```python
from src.eval.fusion import fuse_transcripts

text, edits = fuse_transcripts(["甲乙丙"], ["甲丁丙"], ["甲丁丙"])
assert (text, edits) == ("甲丁丙", [(1, 2, "丁")])
```

The first draft sets the coordinate system. Offsets are zero-based Python character indices in its joined string, with exclusive ends. A returns the original. F requires both peers to agree on the same edit. Single substitutions need matching neighbors on both sides and the same replacement at the main position in both alignment directions. The peer offset can shift within repeated text. Phrase edits allow up to four characters per side between two-character anchors. Phrase anchor positions must agree in both directions and stay inside a turn with the edit. A repeated character may still be resolved as a whole phrase. Single substitutions take precedence. Only U+4E00–U+9FFF edits passing a fixed exclusion list for common numerals, negations and modality markers are eligible. This heuristic cannot guarantee semantic fidelity.

G (the function default) removes pure deletions from F but permits insertions and shorter replacements. No reference text, audio, model calls or inferred speaker times enter the function. Alignment memory scales with the product of draft lengths. Use bounded, corresponding excerpts. [Aggregate results](benchmarks.md#three-draft-fusion) apply to saved drafts, not to real-time captions.

### Second-pass methods

The [comparison](benchmarks.md#second-pass-results) holds all other G edits fixed. The manual and public sets contributed 25 and 124 equal-length proposals across three drafts. Another 35 development cases were excluded from ranking. These are correlated decisions.

Earlier small-model trials used a different candidate generator. Enforcing turn boundaries reduced 61 pilot candidates to 55. The new protected-name check was tested on synthetic inputs only. Of the 55 retained pilot cases, 38 had changed prompts and 17 had unchanged prompts. The original votes cannot establish revised model quality.

For each text judge, clip context at known turn boundaries. Reuse eight identical window pairs across the 184 proposals, yielding 360 comparisons in two orders (720 calls). Adopt a change only when selected in both orders. Invalid or undecided votes cannot authorize a change. Use the completed runs only. Loyal 6GB restarted from scratch and Puli resumed after 30 calls. The 512-token Puli limit was reached in 24 calls. The saved choices cannot establish which replies were truncated. Likelihood scoring instead compares summed candidate token log probabilities following a single full-width colon token, once per pair.

The audio check uses whole matching anchor words and Cohere timestamps. Score both normalized alternatives including anchors with Qwen3-ASR BF16, conditioning on the same audio and Chinese prompt. Exclude prompt and end tokens. Revert only if the original scores strictly higher. All 184 were scorable. Silence changed the margins in five public controls, which establishes audio sensitivity only. Token counts differed in 50 pairs, and Qwen also contributed a draft. These checks score stored alternatives and do not measure end-to-end latency. No judge is enabled in the transcription pipeline.

### TinyASR methods

The [offline trial](benchmarks.md#tinyasr-on-apple-m4) used the local Rust engine with four threads, Traditional Chinese output and conversion to simplified Chinese for scoring. CER therefore does not measure script fidelity. Timing covers audio input through completion, excluding model load.

Count repeated occurrences separately using a frozen 81-term list. Match within output chunks. Report keyword misses divided by reference occurrences (KER) and track extra occurrences separately. Keep unrelated terms from a different source as an interference control. For targeted prompts, rank terms of at least three characters by frequency in the Qwen draft or the reference and retain up to 32. Both use evaluation vocabulary. Reference selection also uses answers. Count coverage only for exact terms that could independently enter the decoding graph. Eligibility does not guarantee activation. Avoid pooling scores across different dictionaries or segmentation rules.

Accelerated replay fed 100 ms blocks. First partial output arrived 0.16–0.88 seconds after the first annotated onset on the replay timeline. Two of six clips committed only at the end. These offsets cannot predict live microphone or per-word latency.
