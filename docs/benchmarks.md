# Benchmarks & Verification Status (Milestone 1)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## Verification Matrix

| Area | Status | Evidence / Scope |
|---|---|---|
| Core alignment, CJK patch, routing, pyannote runner | **Verified (Offline Unit Tests)** | 24 tests in `tests/test_pipeline.py` (synthetic & mocked fixtures; repo root & `/tmp`) |
| Apple Silicon Fast Backends (`vibevoice`, `cohere-*-senko`, `cohere-2b-pyannote`) | **Implemented (Local Cache Required)** | Executed via `scripts/benchmark.py`; no public dataset benchmark published in this commit |
| Hybrid Overlap Routing (`hybrid-cohere-vibevoice`) | **Experimental** | Logic implemented & unit-tested; public dataset accuracy/cost evaluation planned |
| `CER` / `cpCER` / `DER` Scorer & Ground Truth Tooling | **Planned** | Scheduled for Milestone 2 |
| Public Dataset Benchmark Suite | **Planned** | Scheduled for later milestone |
| NVIDIA CUDA / `vLLM` Concurrency Suite | **Planned** | Scheduled for Milestone 4 |

## Public Benchmark Data Policy

- No proprietary or private meeting statistics are included in this public repository.
- Public quantitative metrics are published starting from milestones that include reproducible public datasets and standardized scoring scripts.
