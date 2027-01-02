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

ALLOWED_ROOT_FILES = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "README.zh-TW.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        ".dockerignore",
        ".env.example",
        "data/public/aishell4/manifest.json",
    }
)
ALLOWED_DIR_PREFIXES = (
    "configs/",
    "deploy/",
    "docs/",
    "src/",
    "scripts/",
    "tests/",
)
FORBIDDEN_FRAGMENTS = (
    "data/audio/",
    "data/ground_truth/",
    "data/results/",
    "data/public/aishell4/raw/",
    "data/public/aishell4/audio/",
    "data/public/aishell4/gt/",
    "data/public/aishell4/results/",
    ".git/",
    ".agent/",
    ".venv",
    "__pycache__/",
    ".pytest_cache/",
)
FORBIDDEN_SUFFIXES = (".wav", ".flac", ".m4a", ".mp3", ".pyc", ".pyo", ".DS_Store", ".pem", ".key")

TRACKED_RUNTIME_PACKAGES = (
    "torch",
    "transformers",
    "vllm",
    "mlx-audio",
    "opencc-python-reimplemented",
    "senko",
    "pyannote-audio",
    "huggingface-hub",
    "bitsandbytes",
    "accelerate",
)


def _has_symlink_component(repo_root: Path, rel_path: Path) -> bool:
    """Return True if any path component below repo_root up to and including rel_path is a symlink."""
    cur = repo_root
    for part in rel_path.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def is_forbidden_relpath(rel_posix: str) -> bool:
    """Return True if rel_posix matches private data, real env files, caches, or media artifacts."""
    if rel_posix == BUNDLE_VERSION_FILE:
        return True
    if any(frag in rel_posix for frag in FORBIDDEN_FRAGMENTS):
        return True
    if rel_posix.endswith(FORBIDDEN_SUFFIXES):
        return True
    name = Path(rel_posix).name
    if name == ".env":
        return True
    if name.startswith(".env.") and rel_posix != ".env.example":
        return True
    if name.endswith(".env"):
        return True
    return False


def is_allowed_relpath(rel_posix: str) -> bool:
    """Return True if rel_posix is within the audited public bundle scope and not forbidden."""
    if is_forbidden_relpath(rel_posix):
        return False
    if rel_posix in ALLOWED_ROOT_FILES:
        return True
    return rel_posix.startswith(ALLOWED_DIR_PREFIXES)


def _collect_allowlisted_relpaths_on_disk(repo_root: Path) -> list[str]:
    """Collect sorted POSIX relative paths of allowlisted non-symlink files present on disk."""
    root_resolved = repo_root.resolve()
    rels: set[str] = set()
    for rel_posix in ALLOWED_ROOT_FILES:
        rel_path = Path(rel_posix)
        if not is_allowed_relpath(rel_posix) or _has_symlink_component(repo_root, rel_path):
            continue
        candidate = repo_root / rel_path
        if candidate.is_file():
            try:
                if candidate.resolve().is_relative_to(root_resolved):
                    rels.add(rel_posix)
            except OSError:
                continue
    for prefix in ALLOWED_DIR_PREFIXES:
        base = repo_root / prefix.rstrip("/")
        if not base.is_dir() or base.is_symlink():
            continue
        for candidate in base.rglob("*"):
            try:
                rel_posix = candidate.relative_to(repo_root).as_posix()
            except ValueError:
                continue
            if not is_allowed_relpath(rel_posix):
                continue
            if _has_symlink_component(repo_root, Path(rel_posix)):
                continue
            if candidate.is_file():
                try:
                    if candidate.resolve().is_relative_to(root_resolved):
                        rels.add(rel_posix)
                except OSError:
                    continue
    return sorted(rels)


def compute_bundle_content_sha256(
    repo_root: Path,
    rel_paths: list[str] | None = None,
) -> tuple[str | None, int]:
    """Compute a deterministic SHA-256 over sorted allowlisted POSIX relative paths and file bytes.

    Excludes ``.bundle_version.json``, caches, timestamps, and file modes. Returns ``(None, 0)``
    when no allowlisted files exist under ``repo_root``.
    """
    candidates = sorted(set(rel_paths)) if rel_paths is not None else _collect_allowlisted_relpaths_on_disk(repo_root)
    selected = [rel for rel in candidates if is_allowed_relpath(rel)]
    if not selected:
        return None, 0
    h = hashlib.sha256()
    hashed = 0
    for rel_posix in selected:
        path = repo_root / rel_posix
        if not path.is_file():
            continue
        data = path.read_bytes()
        h.update(rel_posix.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\x00")
        h.update(data)
        h.update(b"\n")
        hashed += 1
    if hashed == 0:
        return None, 0
    return h.hexdigest(), hashed


def _is_git_repo_toplevel(repo_root: Path) -> bool:
    try:
        top_proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return (
            top_proc.returncode == 0
            and bool(top_proc.stdout.strip())
            and Path(top_proc.stdout.strip()).resolve() == repo_root.resolve()
        )
    except Exception:
        return False


def verify_bundle_integrity(repo_root: Path) -> dict[str, Any]:
    """Verify an extracted deploy bundle against its embedded ``bundle_content_sha256``.

    Returns a dict with ``source`` (``git`` | ``bundle`` | ``none``), ``status``
    (``git_repo`` | ``verified`` | ``mismatch`` | ``unknown``), ``expected_sha256``,
    ``actual_sha256``, and ``bundle_file_count``.
    """
    if _is_git_repo_toplevel(repo_root):
        actual_sha, file_count = compute_bundle_content_sha256(repo_root)
        return {
            "source": "git",
            "status": "git_repo",
            "expected_sha256": None,
            "actual_sha256": actual_sha,
            "bundle_file_count": file_count,
        }

    bundle_meta = repo_root / BUNDLE_VERSION_FILE
    actual_sha, file_count = compute_bundle_content_sha256(repo_root)
    if not bundle_meta.is_file():
        return {
            "source": "none",
            "status": "unknown",
            "expected_sha256": None,
            "actual_sha256": actual_sha,
            "bundle_file_count": file_count,
        }

    try:
        data = json.loads(bundle_meta.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Bundle metadata must be an object")
    except (OSError, ValueError):
        return {
            "source": "bundle",
            "status": "mismatch",
            "expected_sha256": None,
            "actual_sha256": actual_sha,
            "bundle_file_count": file_count,
        }

    expected_sha = data.get("bundle_content_sha256")
    if not isinstance(expected_sha, str) or not expected_sha.strip():
        # Legacy bundle exported before content fingerprinting was added.
        return {
            "source": "bundle",
            "status": "unknown",
            "expected_sha256": None,
            "actual_sha256": actual_sha,
            "bundle_file_count": file_count,
        }

    expected_norm = expected_sha.strip().lower()
    expected_count = data.get("bundle_file_count")
    count_ok = expected_count is None or (
        isinstance(expected_count, int) and not isinstance(expected_count, bool) and expected_count == file_count
    )
    status = "verified" if (actual_sha == expected_norm and count_ok) else "mismatch"
    return {
        "source": "bundle",
        "status": status,
        "expected_sha256": expected_norm,
        "actual_sha256": actual_sha,
        "bundle_file_count": file_count,
    }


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
            dirty_val = bool(dirty) if dirty is not None else None
            integrity = verify_bundle_integrity(repo_root)
            if integrity["status"] == "mismatch":
                dirty_val = True
            return (
                str(commit_hash) if commit_hash else None,
                dirty_val,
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


def build_bundle_version_metadata(
    repo_root: Path,
    *,
    rel_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Build sanitized version metadata embedded into clean deploy bundles."""
    git_commit, git_dirty = resolve_git_provenance(repo_root)
    content_sha, file_count = compute_bundle_content_sha256(repo_root, rel_paths=rel_paths)
    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "bundle_content_sha256": content_sha,
        "bundle_file_count": file_count,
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
    integrity = verify_bundle_integrity(repo_root)
    if integrity["status"] == "mismatch":
        git_dirty = True
    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "bundle_content_sha256": integrity["actual_sha256"],
        "bundle_integrity": integrity["status"],
        "benchmark_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "audio_sha256": compute_file_sha256(audio_path),
        "effective_config": dict(effective_config),
        "config_sha256": compute_config_sha256(effective_config),
        "model_revisions": dict(model_revisions) if model_revisions else {},
        "runtime_versions": collect_runtime_versions(),
        "platform": f"{platform.system().lower()}-{platform.machine().lower()}",
        "device": device,
    }
