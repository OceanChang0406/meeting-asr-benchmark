# Third-Party Notices & Licensing Status

## First-party code

The original code is licensed under the [Apache License 2.0](./LICENSE). This grant does not cover third-party software, model weights or datasets.

> - **No Endorsement**: This project is an independent engineering and benchmarking harness and carries no official endorsement from Microsoft, Cohere, pyannote, Senko, Apple, Hugging Face, NVIDIA, vLLM, or the AISHELL-4 authors.

---

## Third-Party Python Libraries (Locked / Applicable Versions)

| Package | Locked / Target Version | Reported License (Verification Basis) | Source / Upstream Reference |
|---|---|---|---|
| `huggingface-hub` | `==2.7.0` | `Apache-2.0` *(verified in local package metadata)* | [github.com/huggingface/huggingface_hub](https://github.com/huggingface/huggingface_hub) |
| `mlx-audio` *(macOS arm64)* | `==0.6.10` | `MIT` *(verified in local package metadata)* | [github.com/Blaizzy/mlx-audio](https://github.com/Blaizzy/mlx-audio) |
| `senko` *(macOS; Linux `[nvidia]` optional)* | `==0.2.2` (macOS) / `@main` (base package in Docker and Colab recipe) | `MIT` *(verified in local `0.2.2` metadata; verify `@main` upstream commit)* | [github.com/narcotic-sh/senko](https://github.com/narcotic-sh/senko) |
| `pyannote-audio` | `>=4.0` (locked `4.2.0`) | `MIT` *(verified in local `4.2.0` metadata)* | [github.com/pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio) |
| `numpy` | `>=1.26` (locked `2.5.5`) | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` *(verified in local `2.5.5` metadata)* | [github.com/numpy/numpy](https://github.com/numpy/numpy) |
| `pyyaml` | `>=6.0` (locked `6.0.4`) | `MIT` *(verified in local `6.0.4` metadata)* | [github.com/yaml/pyyaml](https://github.com/yaml/pyyaml) |
| `requests` | `>=2.31` (locked `2.34.2`) | `Apache-2.0` *(verified in local `2.34.2` metadata)* | [github.com/psf/requests](https://github.com/psf/requests) |
| `soundfile` | `>=0.12` (locked `0.14.0`) | `BSD-3-Clause` *(verified in local `0.14.0` metadata)* | [github.com/bastibe/python-soundfile](https://github.com/bastibe/python-soundfile) |
| `scipy` *(direct project dependency)* | Locked in `uv.lock` | `BSD-3-Clause` *(verify installed wheel metadata)* | [github.com/scipy/scipy](https://github.com/scipy/scipy) |
| `opencc-python-reimplemented` (s2tw display) | `==0.1.7` | `Apache-2.0` (installed metadata and LICENSE.txt) | [PyPI](https://pypi.org/project/opencc-python-reimplemented/0.1.7/) |
| `accelerate` *(`[cuda]` optional)* | `>=1.0` (locked `1.16.0`) | `Apache-2.0` *(unverified in local macOS venv; check upstream repo/PyPI)* | [github.com/huggingface/accelerate](https://github.com/huggingface/accelerate) |
| `bitsandbytes` *(`[cuda]` optional)* | `>=0.48.1` (locked `0.51.0`) | `MIT` *(unverified in local macOS venv; check upstream repo/PyPI)* | [github.com/bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) |
| `transformers` *(CUDA git install)* | `@main` (Colab/Dockerfile) | `Apache-2.0` *(unverified live git HEAD; check upstream repo)* | [github.com/huggingface/transformers](https://github.com/huggingface/transformers) |

---

## Container Images & External Pretrained Models (Not Redistributed)

Users must review and accept upstream terms before pulling container images or downloading weights. No model weights or container layers are bundled in this repository.

| Resource / Model ID | Version / Pinned Revision | License / Access Terms (Verify Upstream) | Source Link |
|---|---|---|---|
| `mlx-community/VibeVoice-ASR-4bit` | `a1a15cb6c7b70f76b588af7e12f6fab34d5ab654` | Derived from MIT upstream `microsoft/VibeVoice`; **verify derivative repo card before commercial use** | [huggingface.co/mlx-community/VibeVoice-ASR-4bit](https://huggingface.co/mlx-community/VibeVoice-ASR-4bit) |
| `mlx-community/cohere-transcribe-2.0-6bit` | `5084d9c8cb806833dbd92568fb333dfb12a4c49a` | Derived from `Apache-2.0` upstream; **verify derivative repo card** | [huggingface.co/mlx-community/cohere-transcribe-2.0-6bit](https://huggingface.co/mlx-community/cohere-transcribe-2.0-6bit) |
| `mlx-community/cohere-transcribe-2.0-nano-6bit` | `bcfe9cf6e6e81ee292267957db51aca8709ed5f6` | Derived from `Apache-2.0` upstream; **verify derivative repo card** | [huggingface.co/mlx-community/cohere-transcribe-2.0-nano-6bit](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-6bit) |
| `pyannote/speaker-diarization-community-1` | Hugging Face Hub default / community-1 | **Gated model** (`CC-BY-4.0` / upstream terms; requires `hf auth login` & manual approval) | [huggingface.co/pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) |
| `CohereLabs/cohere-transcribe-2.0` | CUDA Transformers (P-006B L4) | `Apache-2.0` *(verify the applicable model card and license before use)* | [huggingface.co/CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) |
| `CohereLabs/cohere-transcribe-2.0-nano` | CUDA Transformers (P-006B L4) | `Apache-2.0` *(verify the applicable model card and license before use)* | [huggingface.co/CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) |
| `CohereLabs/cohere-transcribe-2.0-vllm` | vLLM server target | `Apache-2.0` *(unverified live fetch; check HF model card)* | [huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm) |
| `microsoft/VibeVoice-ASR-HF` *(planned P2)* | `transformers>=5.3.0` target | `MIT` *(unverified live fetch; check HF model card)* | [huggingface.co/microsoft/VibeVoice-ASR-HF](https://huggingface.co/microsoft/VibeVoice-ASR-HF) |
| `vllm/vllm-openai:cohere-asr-v2` | Docker container target | `Apache-2.0` (vLLM project; base OS packages under their respective licenses; unverified image digest) | [github.com/vllm-project/vllm](https://github.com/vllm-project/vllm) |
| NVIDIA CUDA Base Images (`13.2.0-runtime-ubuntu24.04` / `13.2.0-devel-ubuntu24.04`) | Dockerfile defaults | Subject to NVIDIA CUDA EULA & Ubuntu OS licenses | [catalog.ngc.nvidia.com](https://catalog.ngc.nvidia.com/) |

---

## Public Benchmark Dataset

| Dataset | Sources | Licensing Disclosure |
|---|---|---|
| `AISHELL-4` (`data/public/aishell4/manifest.json`) | [Hugging Face `AISHELL/AISHELL-4`](https://huggingface.co/datasets/AISHELL/AISHELL-4) · [OpenSLR 111](https://www.openslr.org/111/) | Upstream distributions list `Apache-2.0` (Hugging Face dataset card) and `CC BY-SA 4.0` (OpenSLR 111); **raw audio and prepared slices are NOT bundled** and are downloaded directly by the user via `scripts/prepare_aishell4.py --allow-online`. |

## Native MLX

Optional local dependencies and weights are not redistributed. Tested snapshots (Apache-2.0 model metadata) and runtimes are listed separately.

- [MOSS MLX 8-bit](https://huggingface.co/vanch007/mlx-MOSS-Transcribe-Diarize-8bit/tree/2bb7692bf0736339b925d0bcef07632a62e7bda1) with [moss-transcribe-diarize 0.1.0](https://github.com/vanch007/mlx-MOSS-Transcribe-Diarize/tree/6d3201ad3a422fa36ce557c0b2f41b5a54f5db2a).
- [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B/tree/7278e1e70fe206f11671096ffdd38061171dd6e5) with [mlx-qwen3-asr 0.4.4](https://github.com/moona3k/mlx-qwen3-asr).

Runtime licenses from the tested package metadata are Apache-2.0 for `moss-transcribe-diarize 0.1.0` and `mlx-qwen3-asr 0.4.4`, and MIT for `mlx 0.33.0`. The MOSS 8-bit snapshot is a third-party conversion. Verify the pinned vanch007 model card and upstream weight terms separately before use or redistribution.
