# Experimental Design & Engineering Heuristics

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## 1. CJK Word-Level Alignment Patch (`src/asr/cohere_patch.py`)

When running `mlx-audio` on Mandarin or mixed Chinese-English speech:
- Subword byte-fallback tokens (`<0x..>`) must be buffered until complete UTF-8 sequences decode, avoiding character loss.
- ASCII alphanumeric subwords are coalesced when followed by non-whitespace continuations so English acronyms keep coherent timestamps.
- Long, fast utterances can trigger CTC alignment length mismatches (`ValueError` in `ctc_spans`); `apply_cohere_alignment_patch()` catches this and runs `linear_fallback_align()` so inference does not abort mid-recording while recording the chunk index in `alignment_fallback_chunks`.

## 2. Aligner Smoothing Heuristics (`src/alignment/aligner.py`)

Raw word-vs-diarizer overlap checks suffer from two common failure modes:
- **Boundary bleed**: A trailing word overlaps a tiny tail (`<= 0.06s`) of a speaker turn. Step 2 checks surrounding gaps and snaps short spillover across turns.
- **Micro-island smoothing**: Short runs of up to `island_max_words = 2` words with total duration `<= island_max_duration` (`0.4s`) flanked by the same non-`None` speaker are smoothed into the surrounding speaker; there is no filler-word exemption in this implementation.

## 3. Overlap-Triggered Hybrid Routing (`src/routing/`)

- **Conservative trigger**: Skip loading `VibeVoice-ASR` completely when `pyannote` segmentation finds zero qualifying overlap intervals (`>= overlap_min_sec`, default `0.5s`).
- **Budget cap**: Sort candidate fallback windows by `overlap_seconds` descending, overlap ratio (`overlap_seconds / duration`) descending, and `start` time ascending (`src/routing/overlap_detector.py`), greedily select under `max_fallback_ratio` (`0.25` CLI default), and re-sort selected windows chronologically before splicing.
- **Empty-output fallback (v1)**: `splice_hybrid_turns()` preserves Fast Path turns when a VibeVoice fallback window emits empty output; any non-empty mapped VibeVoice window overrides Fast Path turns in v1.
- **Known limitations in v1**: Single-speaker override guarding (`min_override_speakers=2`), repetition hallucination detection, and separate Fast-vs-Hybrid adoption telemetry are deferred to Milestone 2.
