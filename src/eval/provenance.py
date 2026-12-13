"""Reproducibility and provenance metadata collector for ASR/GPU benchmarks."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

BUNDLE_VERSION_FILE = ".bundle_version.json"

TRACKED_RUNTIME_PACKAGES = (
    "torch",
    "transformers",
    "vllm",
    "mlx-audio",
    "senko",
    "pyannote-audio",
    "huggingface-hub",
    "bitsandbytes",
    "accelerate",
)


def compute_file_sha256(path: Path) -> str | None:
    """Compute SHA-256 hex digest for an existing file, or None if unreadable."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            while chunk := fh.read(1024 * 1024):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def compute_config_sha256(config: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of normalized runtime parameters."""
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_git_provenance(repo_root: Path) -> tuple[str | None, bool | None]:
    """Resolve (git_commit, git_dirty) from Git when repo_root is the toplevel, else bundle metadata."""
    try:
        top_proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if (
            top_proc.returncode == 0
            and top_proc.stdout.strip()
            and Path(top_proc.stdout.strip()).resolve() == repo_root.resolve()
        ):
            commit_proc = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if commit_proc.returncode == 0 and commit_proc.stdout.strip():
                commit_hash = commit_proc.stdout.strip()
                status_proc = subprocess.run(
                    ["git", "status", "--porcelain"],
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                dirty: bool | None = (
                    bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
                )
                return commit_hash, dirty
    except Exception:
        pass

    bundle_meta = repo_root / BUNDLE_VERSION_FILE
    if bundle_meta.is_file():
        try:
            data = json.loads(bundle_meta.read_text(encoding="utf-8"))
            commit_hash = data.get("git_commit")
            dirty = data.get("git_dirty")
            return (
                str(commit_hash) if commit_hash else None,
                bool(dirty) if dirty is not None else None,
            )
        except Exception:
            pass

    return None, None


def collect_runtime_versions(packages: tuple[str, ...] = TRACKED_RUNTIME_PACKAGES) -> dict[str, str | None]:
    """Collect Python and key ML package versions (None when absent on platform)."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    return versions


def build_bundle_version_metadata(repo_root: Path) -> dict[str, Any]:
    """Build sanitized version metadata embedded into clean deploy bundles."""
    git_commit, git_dirty = resolve_git_provenance(repo_root)
    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "exported_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def collect_provenance(
    *,
    repo_root: Path,
    audio_path: Path,
    effective_config: dict[str, Any],
    model_revisions: dict[str, Any] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Collect privacy-safe reproducibility provenance for a benchmark run."""
    git_commit, git_dirty = resolve_git_provenance(repo_root)
    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "benchmark_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "audio_sha256": compute_file_sha256(audio_path),
        "effective_config": dict(effective_config),
        "config_sha256": compute_config_sha256(effective_config),
        "model_revisions": dict(model_revisions) if model_revisions else {},
        "runtime_versions": collect_runtime_versions(),
        "platform": f"{platform.system().lower()}-{platform.machine().lower()}",
        "device": device,
    }
