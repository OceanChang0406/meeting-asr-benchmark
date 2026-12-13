# Architecture Design (Milestone 3: Modular Backends & AISHELL-4)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## Modular Package Architecture

Milestone 3 decouples inference engines, diarizers, pipelines, and evaluation utilities so Apple Silicon MLX modules and NVIDIA CUDA/vLLM adapters share a uniform aligned transcript schema without importing platform-specific libraries at import time.

## Package Map

- `src/asr/`:
  - `cohere_patch.py`: CJK UTF-8 byte-fallback reassembly & CTC `linear_fallback_align()`
  - `cohere_mlx.py` / `vibevoice_mlx.py`: lazy-imported Apple Silicon MLX loaders & inference
  - `cohere_vllm.py`: Transformers CUDA loader (`load_cohere_transformers_cuda()`), official `chunks[].timestamp` normalizer (`extract_transformers_words()`), and OpenAI `/v1/audio/transcriptions` HTTP client (`transcribe_cohere_vllm_http()`)
- `src/diarization/`:
  - `senko_runner.py`: platform-aware Senko device resolution (`auto` -> `coreml` on macOS, `cuda` on Linux when available, else `cpu`) & `mer_cos` clustering runner
  - `pyannote_runner.py`: `pyannote/speaker-diarization-community-1` runner with `exclusive`/`standard` turns and `mps -> cpu` fallback
- `src/alignment/aligner.py`: word-to-turn voting, tight-gap pause snapping, `>= 1.5s` turn splitting, and micro-island smoothing
- `src/routing/`:
  - `overlap_detector.py`: pyannote segmentation overlap detection & `enforce_fallback_budget()`
  - `hybrid_router.py`: window slicing, `CAM++` speaker mapping, hallucination guards, & `summarize_fallback_windows()`
- `src/pipeline/`:
  - `fast.py`: unified Fast Path pipelines (`run_cohere_senko`, `run_cohere_cuda_senko`, `run_cohere_vllm_senko`, `run_cohere_pyannote`, `run_vibevoice`)
  - `hybrid.py`: experimental `run_hybrid_cohere_vibevoice()` pipeline
- `src/eval/`:
  - `metrics.py`: `CER`, `cpCER`, interval-intersection `DER`, boundary-straddling checks, and word-level slicing across MLX/CUDA/vLLM backends
  - `aishell4.py`: Praat TextGrid (long/short) & RTTM parsers, inline tag cleanup (`<sil>`, `<%>`), utterance normalization, and time-window cropping
- `configs/`: `m4_default.yaml` and `cuda_default.yaml` loaded with strict YAML key/type/choice validation (`validate_yaml_defaults()`) overridden by explicit CLI flags
- `scripts/`: `benchmark.py`, `prepare_aishell4.py`, `build_gt_reviewer.py`, `score.py`
