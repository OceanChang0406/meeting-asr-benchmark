"""Inspect NVIDIA GPU, CUDA, PyTorch, vLLM, ASR/Diarization packages, and HF cache readiness."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark import default_hf_home, load_dotenv


def _parse_version_tuple(raw: str | None) -> tuple[int, int]:
    """Extract leading (major, minor) integer tuple from a version string."""
    if not raw:
        return (0, 0)
    cleaned = raw.split("+", 1)[0].split("-", 1)[0]
    parts = []
    for token in cleaned.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
        if len(parts) == 2:
            break
    while len(parts) < 2:
        parts.append(0)
    return (parts[0], parts[1])


def evaluate_gpu_compatibility(
    *,
    sm_major: int | None,
    sm_minor: int | None,
    torch_version: str | None,
    cuda_version: str | None,
) -> list[str]:
    """Return human-readable architecture compatibility warnings (e.g., Blackwell sm_120)."""
    warnings: list[str] = []
    if sm_major is None or sm_minor is None:
        warnings.append("No CUDA GPU detected by PyTorch; CPU-only mode.")
        return warnings

    sm = sm_major * 10 + sm_minor
    torch_tuple = _parse_version_tuple(torch_version)
    cuda_tuple = _parse_version_tuple(cuda_version)

    if sm >= 120:
        if cuda_tuple < (12, 8):
            warnings.append(
                f"Blackwell sm_{sm} GPU detected with CUDA {cuda_version}; CUDA >= 12.8 is required."
            )
        if torch_tuple < (2, 7):
            warnings.append(
                f"Blackwell sm_{sm} GPU detected with PyTorch {torch_version}; PyTorch >= 2.7 (cu128) is recommended."
            )
    return warnings


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


VCS_PACKAGES = ("transformers", "senko")


def _vcs_commit(name: str) -> str | None:
    """Return the commit pip recorded for a git-installed package (PEP 610 direct_url.json), if any.

    A missing, unreadable or malformed record counts as not recorded.
    """
    try:
        raw = importlib.metadata.distribution(name).read_text("direct_url.json")
    except (importlib.metadata.PackageNotFoundError, OSError, UnicodeDecodeError):
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    vcs_info = data.get("vcs_info") if isinstance(data, dict) else None
    commit = vcs_info.get("commit_id") if isinstance(vcs_info, dict) else None
    return commit if isinstance(commit, str) and commit.strip() else None


def gpu_name_matches(actual: str | None, required: str) -> bool:
    """Compare GPU names case- and whitespace-insensitively."""
    return " ".join(str(actual or "").split()).casefold() == " ".join(required.split()).casefold()


def _nvidia_smi_info() -> dict[str, Any] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        first = [part.strip() for part in out.splitlines()[0].split(",")]
        return {
            "name": first[0],
            "driver_version": first[1],
            "memory_total_mib": float(first[2]),
            "memory_free_mib": float(first[3]),
        }
    except Exception:
        return None


def collect_env_report() -> dict[str, Any]:
    """Collect GPU, runtime, package versions, HF cache path, and disk headroom."""
    torch_ver = _pkg_version("torch")
    cuda_ver: str | None = None
    cuda_available = False
    gpu_name: str | None = None
    sm_major: int | None = None
    sm_minor: int | None = None
    vram_bytes: int | None = None

    try:
        import torch

        cuda_ver = getattr(torch.version, "cuda", None)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            sm_major = int(props.major)
            sm_minor = int(props.minor)
            vram_bytes = int(props.total_memory)
    except ImportError:
        pass

    hf_home = Path(os.environ.get("HF_HOME", "").strip() or default_hf_home())
    try:
        hf_home_exists = hf_home.exists()
        disk_target = hf_home if hf_home_exists else Path.cwd()
        disk_free_gib = round(shutil.disk_usage(disk_target).free / (1024**3), 2)
    except OSError:
        hf_home_exists = False
        disk_free_gib = round(shutil.disk_usage(Path.cwd()).free / (1024**3), 2)

    packages = {
        "torch": torch_ver,
        "transformers": _pkg_version("transformers"),
        "vllm": _pkg_version("vllm"),
        "senko": _pkg_version("senko"),
        "pyannote-audio": _pkg_version("pyannote-audio"),
        "bitsandbytes": _pkg_version("bitsandbytes"),
        "accelerate": _pkg_version("accelerate"),
        "huggingface-hub": _pkg_version("huggingface-hub"),
    }

    warnings = evaluate_gpu_compatibility(
        sm_major=sm_major,
        sm_minor=sm_minor,
        torch_version=torch_ver,
        cuda_version=cuda_ver,
    )

    return {
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "compute_capability": f"sm_{sm_major}{sm_minor}" if sm_major is not None else None,
        "vram_gib": round(vram_bytes / (1024**3), 2) if vram_bytes else None,
        "cuda_version": cuda_ver,
        "nvidia_smi": _nvidia_smi_info(),
        "packages": packages,
        "package_commits": {name: _vcs_commit(name) for name in VCS_PACKAGES},
        "python_version": platform.python_version(),
        "hf_home": str(hf_home),
        "hf_home_exists": hf_home_exists,
        "disk_free_gib": disk_free_gib,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Return non-zero exit status if CUDA is unavailable (after saving diagnostics)",
    )
    parser.add_argument(
        "--require-gpu",
        type=str,
        default=None,
        metavar="NAME",
        help=(
            "Also require torch to report this GPU name, e.g. 'NVIDIA L4' (case-insensitive); "
            "implies --require-cuda"
        ),
    )
    args = parser.parse_args(argv)

    report = collect_env_report()
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")

    if (args.require_cuda or args.require_gpu is not None) and not report.get("cuda_available"):
        print("ERROR: --require-cuda set, but CUDA is not available.", file=sys.stderr)
        return 1
    if args.require_gpu is not None and not gpu_name_matches(report.get("gpu_name"), args.require_gpu):
        print(
            f"ERROR: --require-gpu {args.require_gpu!r}, but torch reports {report.get('gpu_name')!r}.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
