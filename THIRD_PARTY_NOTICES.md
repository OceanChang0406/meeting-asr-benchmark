# Third-Party Notices & Licensing Status

## First-party code

The original code is licensed under the [Apache License 2.0](./LICENSE). This grant does not cover third-party software, model weights or datasets.

> - **No Endorsement**: This project is an independent engineering and benchmarking harness and carries no official endorsement from Microsoft, Cohere, pyannote, Senko, Apple, Hugging Face, or any dataset maintainers.

---

## Third-Party Libraries

| Component | Package / Source | Purpose in Pipeline | Upstream License (Verify Upstream) |
|---|---|---|---|
| Hugging Face Hub | `huggingface-hub` | Local snapshot resolution & download control | Apache-2.0 |
| MLX Audio | `mlx-audio` | Apple Silicon MLX inference for Cohere & VibeVoice | MIT (verify upstream repo) |
| Senko | `senko` | Fast speaker diarization using CoreML / CAM++ | MIT / upstream terms (verify upstream repo) |
| pyannote.audio | `pyannote-audio` | Speaker diarization (`exclusive`/`standard`) & overlap segmentation | MIT |

## External Pretrained Models (Not Redistributed)

Users must review and accept each upstream model's license and access terms before downloading weights:

| Model ID | Source | Gating / Notes |
|---|---|---|
| `mlx-community/VibeVoice-ASR-4bit` | Hugging Face | Derived 4-bit MLX conversion of `microsoft/VibeVoice-ASR` (MIT upstream; check MLX repo card) |
| `mlx-community/cohere-transcribe-2.0-6bit` | Hugging Face | Derived 6-bit MLX conversion of `CohereLabs/cohere-transcribe-2.0` (Apache-2.0 upstream; check model card) |
| `mlx-community/cohere-transcribe-2.0-nano-6bit` | Hugging Face | Derived 6-bit MLX conversion of `CohereLabs/cohere-transcribe-2.0-nano` (Apache-2.0 upstream; check model card) |
| `pyannote/speaker-diarization-community-1` | Hugging Face | **Gated model** — requires Hugging Face login (`hf auth login`) and upstream terms acceptance |

No model weights are bundled in this repository.
