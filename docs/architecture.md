# Architecture Design (Milestone 2: Evaluation & Hybrid Safeguards)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## Pipeline & Evaluation Architecture

Milestone 2 extends the Apple Silicon baseline with standardized speaker-attributed scoring (`src/eval/metrics.py`), interactive browser-free local review HTML generation (`scripts/build_gt_reviewer.py`), and production guardrails for the experimental hybrid router (`src/routing/hybrid_router.py`).

## New & Updated Components

- **`src/eval/metrics.py`**:
  - `compute_cer()` & `compute_cpcer()`: NFKC + punctuation-normalized Levenshtein character error rate and speaker-permutation-invariant `cpCER` using optimal Linear Sum Assignment (`scipy.optimize.linear_sum_assignment`).
  - `compute_der()`: Diarization Error Rate supporting configurable forgiveness `--collar` (`0.25s` and strict `0.0s`) via overlapping event decomposition (`missed`, `false_alarm`, `confusion`).
  - **Word-level vs. interval window slicing**: `cohere-*` and `hybrid-*` slice words precisely within `[window_start, window_end]`; `load_diarization_turns_from_benchmark_json()` intersects raw intervals against `[window_start, window_end]` after filtering `None` timestamps, decoupling `DER` fairness from turn-level text boundaries.
- **`src/routing/hybrid_router.py`**:
  - `detect_vibevoice_hallucination()`: rejects Slow Path overrides whose output rate exceeds `14 chars/s` (`len >= 20`) or exhibits repetitive 3-gram collapse (`len >= 30`, unique 3-gram ratio `< 0.35`).
  - `summarize_fallback_windows()`: computes `fallback_acceptance_rate`, `effective_fallback_ratio`, `discarded_fallback_seconds`, and reverts reasons (`empty`, `single_speaker`, `hallucination_*`).
- **`scripts/benchmark.py`**:
  - Separates `fast_path_char_retention_ratio` from `hybrid_vs_fast_char_ratio`.
- **`scripts/score.py` & `scripts/build_gt_reviewer.py`**:
  - CLI validation for `--collar >= 0` and `--window-start < --window-end`; JSON + Markdown scoring table output and standalone single-file HTML annotation tool that exports window-relative GT JSON while applying `playback_offset = window_start` for full recordings (or `0s` with `--audio-is-cropped`).
