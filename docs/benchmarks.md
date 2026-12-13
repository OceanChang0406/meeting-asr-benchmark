# Benchmarks & Verification Status (Milestone 2)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## Verification Matrix

| Area | Status | Evidence / Scope |
|---|---|---|
| Core alignment, CJK patch, routing & guardrails | **Verified (Offline Unit Tests)** | `tests/test_pipeline.py` (synthetic & mocked fixtures) |
| `CER` / `cpCER` / interval `DER` scorer & window slicing | **Verified (Offline Unit Tests)** | `tests/test_eval.py` & `tests/test_pipeline.py` (46 tests total across repo & `/tmp`) |
| `build_gt_reviewer.py` & `score.py` CLI | **Verified (Synthetic CLI Tests)** | `score.py --window-start/--window-end/--collar` and `build_gt_reviewer.py` full vs `--audio-is-cropped` playback + scoring tested |
| Hybrid Overlap Routing (`hybrid-cohere-vibevoice`) | **Experimental** | Safeguards & adoption metrics implemented; public dataset numbers pending M3 |
| Public Dataset Benchmark Suite | **Planned** | Scheduled for Milestone 3 |
| NVIDIA CUDA / `vLLM` Concurrency Suite | **Planned** | Scheduled for Milestone 4 |

## Public Benchmark Data Policy

- Private or proprietary recordings, transcripts, and internal benchmark tables are excluded from this public candidate history.
- Reproducible public evaluation tables appear starting in Milestone 3.
