# Experimental Design & Quality Safeguards (Milestone 2)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## 1. Hybrid Hallucination & Revert Guardrails

Running an autoregressive 7B model (`VibeVoice-ASR`) on dense short windows can occasionally produce degenerate repetition loops or collapse an overlapped window into a single speaker. Milestone 2 enforces three safeguards before replacing Fast Path turns in any fallback window:
1. **Non-empty check**: empty structured outputs revert to Fast Path (`empty`).
2. **Multi-speaker check (`min_override_speakers=2`)**: single-speaker VibeVoice outputs inside an overlap window revert to Fast Path (`single_speaker`) so Fast Path multi-speaker turn boundaries are preserved.
3. **Repetition hallucination detector (`detect_vibevoice_hallucination`)**: triggers on abnormal speech rate (`> 14 non-punct chars/sec` on windows with `>= 20` chars) or low unique 3-gram diversity (`< 0.35` on strings with `>= 30` chars).

## 2. Adoption & Cost Accountability

Because reverted fallback windows still consume wall-clock compute without improving final transcript quality, `summarize_fallback_windows()` tracks:
- `fallback_acceptance_rate`: accepted windows divided by executed windows.
- `effective_fallback_ratio`: audio duration actually replaced divided by total recording duration.
- `discarded_fallback_seconds`: inference time spent on reverted Slow Path windows.

## 3. Evaluation Fairness Refinements (`metrics.py`)

- Word-level timestamps (`cohere-*`, `hybrid-*`) enable exact `[window_start, window_end]` slicing for both text and diarization turns.
- When `vibevoice` turns straddle a window boundary, `find_boundary_straddling_turns()` emits an explicit warning for `CER`/`cpCER` interpretation while `DER` strictly slices every speaker turn interval against `[window_start, window_end]`.
