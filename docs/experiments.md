# Experimental Design & AISHELL-4 Protocol (Milestone 3)

[Back to README](../README.md) · [繁體中文版](../README.zh-TW.md)

## 1. Cross-Platform Dependency & Import Isolation

- `pyproject.toml` pins `mlx-audio==0.6.10` and `senko==0.2.2` behind `sys_platform == 'darwin'` environment markers so `uv sync` and Linux `[cuda]` environments resolve cleanly.
- Fast/Hybrid pipelines and CLI entrypoints lazy-import `mlx` modules inside execution functions so Linux servers and unit tests import shared logic (`metrics.py`, `aligner.py`, `cohere_vllm.py`) without macOS packages installed.

## 2. Strict YAML Configuration Precedence

`scripts/benchmark.py` resolves defaults in strict order:
1. Built-in `argparse` defaults
2. `--config path/to/config.yaml` validated against known `argparse` destinations, scalar types, and `choices` (`validate_yaml_defaults()`)
3. Explicit command-line flags (highest precedence, including `BooleanOptionalAction` `--allow-online` / `--no-allow-online`)

## 3. Reproducible AISHELL-4 Ground Truth Cleaning (`src/eval/aishell4.py`)

Public multi-channel far-field AISHELL-4 sessions contain Praat `.TextGrid` transcriptions and `.rttm` speaker segments:
- `prepare_aishell4.py` extracts a single deterministic microphone array channel (`--channel 0`), downmixes to `16 kHz mono 16-bit PCM WAV`, records source FLAC SHA-256 digests plus cropped WAV/GT SHA-256 checksums into `data/public/aishell4/manifest.json`, and keeps synthetic concatenation (`long_60m_synthetic`) explicitly segregated as `stress_test_only`.
- `clean_aishell4_text()` strips inline non-lexical tags (`<sil>`, `<%>`, `<~>`, `<*>`) while preserving spoken Chinese/English characters; no external simplified-to-traditional conversion is applied because `metrics.py` evaluates normalized characters verbatim against the TextGrid reference.
