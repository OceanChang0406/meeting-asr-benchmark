# Configurable base image: use nvidia/cuda:12.8.0-devel-ubuntu22.04 for RTX 5090 (sm_120)
ARG BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04
FROM ${BASE_IMAGE}

ARG TORCH_CUDA_ARCH=""
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/vault/hf_cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_XET=1 \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH}

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    git \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv and Python 3.12
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN uv python install 3.12

WORKDIR /app
COPY pyproject.toml uv.lock /app/

# Install locked base + CUDA extras without Apple-only packages (mlx-audio / senko Darwin marker skipped)
RUN uv sync --frozen --extra cuda --no-dev

# Install cutting-edge Transformers for Cohere Transcribe 2 + VibeVoice-ASR-HF + Senko NVIDIA CUDA
RUN uv pip install --python .venv/bin/python \
    "transformers[torch,audio] @ git+https://github.com/huggingface/transformers" \
    "senko[nvidia] @ git+https://github.com/narcotic-sh/senko.git"

ARG GIT_COMMIT=""
ARG GIT_DIRTY=""

# Copy only whitelisted code/config directories (public AISHELL-4 audio/GT are prepared inside the container or mounted)
COPY LICENSE README.md README.zh-TW.md THIRD_PARTY_NOTICES.md CONTRIBUTING.md .dockerignore .env.example .bundle_version.jso[n] /app/
COPY data/public/aishell4/manifest.json /app/data/public/aishell4/manifest.json
COPY configs /app/configs
COPY deploy /app/deploy
COPY docs /app/docs
COPY src /app/src
COPY scripts /app/scripts
COPY tests /app/tests

ENV PATH="/app/.venv/bin:${PATH}"

# Preserve optional Git provenance passed at docker build time when .bundle_version.json is absent; never forge a SHA.
RUN python deploy/cuda/write_provenance.py --app-root /app --git-commit "${GIT_COMMIT}" --git-dirty "${GIT_DIRTY}"

CMD ["python", "deploy/cuda/check_env.py"]
