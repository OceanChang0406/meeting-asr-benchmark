# Third-Party Notices & Licensing Status

## First-party code

The original code is licensed under the [Apache License 2.0](./LICENSE). This grant does not cover third-party software, model weights or datasets.

> - **No Endorsement**: This project is an independent engineering and benchmarking harness and carries no official endorsement from Microsoft, Cohere, pyannote, Senko, Apple, Hugging Face, NVIDIA, or the AISHELL-4 authors.

---

## Third-Party Libraries & Models

| Component | Source / ID | License / Terms (Verify Upstream) |
|---|---|---|
| `huggingface-hub`, `pyyaml`, `requests`, `numpy`, `soundfile` | PyPI | Permissive OSS licenses (`Apache-2.0` / `MIT` / `BSD`) |
| `mlx-audio` *(macOS arm64)* | PyPI / GitHub | MIT (verify upstream repo) |
| `senko` *(macOS `0.2.2`; Linux `[nvidia]` optional)* | PyPI / `narcotic-sh/senko` | Check upstream repository license |
| `pyannote-audio` + `pyannote/speaker-diarization-community-1` | PyPI / Hugging Face | MIT library; **gated model** requiring `hf auth login` & upstream terms acceptance |
| `accelerate`, `bitsandbytes` *(`[cuda]` optional extra)* | PyPI | Apache-2.0 / MIT |
| `CohereLabs/cohere-transcribe-2.0` / `-nano` / `-vllm` & MLX 6-bit derivatives | Hugging Face | Apache-2.0 upstream (verify derivative MLX model cards) |
| `mlx-community/VibeVoice-ASR-4bit` | Hugging Face | Derived 4-bit MLX conversion of `microsoft/VibeVoice-ASR` (MIT upstream) |

## Public Benchmark Dataset

| Dataset | Sources | Licensing Disclosure |
|---|---|---|
| `AISHELL-4` (`data/public/aishell4/manifest.json`) | [Hugging Face `AISHELL/AISHELL-4`](https://huggingface.co/datasets/AISHELL/AISHELL-4) & [OpenSLR 111](https://www.openslr.org/111/) | Upstream distributions list `Apache-2.0` (Hugging Face dataset card) and `CC BY-SA 4.0` (OpenSLR 111); **raw audio and prepared slices are NOT bundled** and are downloaded directly by the user via `scripts/prepare_aishell4.py --allow-online`. |
