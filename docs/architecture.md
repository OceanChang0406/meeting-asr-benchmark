# Architecture Design (Milestone 1: Apple Silicon Baseline)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## Design Principles

1. **Decouple ASR Accuracy from Diarization Cost**: Large 7B Audio-LLMs (`VibeVoice-ASR`) capture overlapping speakers jointly but require heavy memory bandwidth and high per-minute compute. Pairing a fast 2B/450M ASR model (`Cohere Transcribe 2`) with dedicated diarization (`Senko` / `pyannote`) enables low-latency batch processing.
2. **Preserve Long-Form CJK Integrity**: Upstream `mlx-audio` tokenization can drop incomplete UTF-8 byte tokens or raise `ValueError` in CTC forced alignment when dense fast speech exceeds chunk boundaries (`src/asr/cohere_patch.py`).
3. **Selective Overlap Refinement (Experimental)**: Rather than running a 7B model over an entire recording, `hybrid-cohere-vibevoice` runs `pyannote` segmentation to locate overlap intervals, caps total rerun duration with a deterministic budget, re-transcribes only dense overlap windows with `VibeVoice-ASR`, and maps local speakers back onto global IDs using `CAM++` speaker centroids.

## Module Inventory (Milestone 1)

- `src/asr/cohere_patch.py`: Monkey-patches `mlx_audio` CJK alignment to reassemble UTF-8 byte-fallback tokens, merge ASCII subwords, count non-punctuation characters, and fall back to monotonic `linear_fallback_align()` when `ctc_spans` raises `ValueError`.
- `src/diarization/pyannote_runner.py`: Resolves `auto` -> `mps`/`cpu` PyTorch devices, retries on `cpu` if MPS fails with `RuntimeError`, and extracts both `exclusive` and `standard` speaker turns.
- `src/alignment/aligner.py`: Maps word-level timestamps to speaker turns via:
  1. Max interval overlap voting (with `nearest_tolerance = 0.5s` fallback)
  2. Tight-gap pause-boundary snapping (`tight_gap = 0.06s`, `pause_gap = 0.25s`)
  3. Micro-island smoothing (`island_max_words = 2`, `island_max_duration = 0.4s`, flanked by the same non-`None` speaker; no filler-word exemption)
  4. Grouping consecutive same-speaker words into turns (`src/alignment/aligner.py` merges purely by speaker in Milestone 1; `turn_pause_split = 1.5s` same-speaker pause splitting is added in Milestone 2)
- `src/routing/overlap_detector.py`: Runs `pyannote/speaker-diarization-community-1` segmentation to extract `overlap_intervals`, expands intervals into pause-snapped windows, and enforces `max_fallback_ratio` by sorting candidate windows by `overlap_seconds` descending, overlap ratio (`overlap_seconds / duration`) descending, and `start` time ascending.
- `src/routing/hybrid_router.py`: Slices temporary 16 kHz WAV windows, extracts `CAM++` embeddings via Senko when global centroids are available, solves optimal global-local speaker assignment, and splices verified windows back into Fast Path turns.
- `scripts/benchmark.py`: Single CLI runner for `vibevoice`, `cohere-nano-senko`, `cohere-2b-senko`, `cohere-2b-pyannote`, and `hybrid-cohere-vibevoice`.
