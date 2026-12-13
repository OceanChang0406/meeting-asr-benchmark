# Contributing to Meeting ASR Benchmark

Thank you for your interest in contributing to this project.

## Development Environment

- **Python**: `>=3.12,<3.13` (defined in `pyproject.toml`)
- **Package Manager**: `uv` with locked dependencies in `uv.lock`
- **Local Setup**:
  ```bash
  uv sync
  ```

## Running Tests

All unit tests run offline using synthetic fixtures and mocks without private data, GPUs, or downloaded model weights:

```bash
root="$(git rev-parse --show-toplevel)"
"$root/.venv/bin/python" -B -m unittest discover -s tests -v
(cd /tmp && PYTHONPATH="$root" "$root/.venv/bin/python" -B -m unittest discover -s "$root/tests" -v)
```

Before opening a pull request, also run:

```bash
uv lock --check
git diff --check
```

## Privacy & Data Hygiene

**Never commit or attach private/sensitive materials**, including:
- Private meeting recordings (`.wav`, `.flac`, `.mp3`, `.m4a`)
- Private transcripts or internal ground-truth annotations
- Real `.env` files, API keys, Hugging Face tokens (`hf_*`), or local filesystem paths containing personal usernames
- Unverified benchmark outputs or fabricated performance metrics

Use public datasets or synthetic audio fixtures when adding test cases.

## Commit Style

Please follow Conventional Commits (`feat(...)`, `fix(...)`, `refactor(...)`, `docs(...)`, `test(...)`).
