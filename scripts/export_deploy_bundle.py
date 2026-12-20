"""Export a clean code-only deployment bundle (.tar.gz) for Colab or GPUTW without private data."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.provenance import (
    ALLOWED_DIR_PREFIXES,
    ALLOWED_ROOT_FILES,
    BUNDLE_VERSION_FILE,
    FORBIDDEN_FRAGMENTS,
    FORBIDDEN_SUFFIXES,
    _has_symlink_component,
    build_bundle_version_metadata,
    is_allowed_relpath,
    is_forbidden_relpath,
)


def _git_tracked_relpaths(repo_root: Path) -> list[str]:
    """Return Git-tracked POSIX relative paths after verifying repo_root is the Git toplevel."""
    root_resolved = repo_root.resolve()
    top_proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(root_resolved),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if top_proc.returncode != 0 or not top_proc.stdout.strip():
        raise RuntimeError(f"Refusing to export bundle outside a Git repository: {repo_root}")
    if Path(top_proc.stdout.strip()).resolve() != root_resolved:
        raise RuntimeError(f"repo_root {repo_root} is not the Git repository toplevel")

    ls_proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=str(root_resolved),
        capture_output=True,
        timeout=10,
        check=False,
    )
    if ls_proc.returncode != 0:
        raise RuntimeError(f"git ls-files failed in {repo_root}: {ls_proc.stderr.decode('utf-8', 'replace')}")

    rels: list[str] = []
    for raw in ls_proc.stdout.split(b"\x00"):
        if raw:
            rels.append(Path(raw.decode("utf-8")).as_posix())
    return sorted(set(rels))


def collect_bundle_paths(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Intersect Git-tracked files with audited allowlist, rejecting symlinks and private files."""
    root_resolved = repo_root.resolve()
    tracked = _git_tracked_relpaths(repo_root)
    selected: list[Path] = []

    for rel_posix in tracked:
        if not is_allowed_relpath(rel_posix):
            continue
        rel_path = Path(rel_posix)
        if _has_symlink_component(repo_root, rel_path):
            continue
        candidate = repo_root / rel_path
        if not candidate.is_file():
            continue
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(root_resolved):
            continue
        selected.append(candidate)

    return sorted(set(selected))


def _sanitize_tarinfo(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo:
    """Strip host UID/GID and usernames from tar archive headers."""
    tarinfo.uid = 0
    tarinfo.gid = 0
    tarinfo.uname = ""
    tarinfo.gname = ""
    return tarinfo


def export_deploy_bundle(out_path: Path, repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Build a sanitized .tar.gz code bundle under prefix 'ASR/' and return audit stats."""
    paths = collect_bundle_paths(repo_root)
    for p in paths:
        rel_posix = p.relative_to(repo_root).as_posix()
        if not is_allowed_relpath(rel_posix) or _has_symlink_component(repo_root, Path(rel_posix)):
            raise AssertionError(f"Refusing to bundle disallowed path: {rel_posix}")

    rel_paths = [p.relative_to(repo_root).as_posix() for p in paths]
    meta = build_bundle_version_metadata(repo_root, rel_paths=rel_paths)
    if not meta.get("git_commit"):
        raise RuntimeError(f"Missing verifiable git_commit for bundle export from {repo_root}")

    version_payload = json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tf:
        for p in paths:
            arcname = f"ASR/{p.relative_to(repo_root).as_posix()}"
            tf.add(p, arcname=arcname, recursive=False, filter=_sanitize_tarinfo)
        info = tarfile.TarInfo(name=f"ASR/{BUNDLE_VERSION_FILE}")
        info.size = len(version_payload)
        _sanitize_tarinfo(info)
        tf.addfile(info, io.BytesIO(version_payload))

    h = hashlib.sha256()
    with out_path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return {
        "out_path": str(out_path),
        "file_count": len(paths) + 1,
        "sha256": h.hexdigest(),
        "size_bytes": out_path.stat().st_size,
        "git_commit": meta.get("git_commit"),
        "git_dirty": meta.get("git_dirty"),
        "bundle_content_sha256": meta.get("bundle_content_sha256"),
        "bundle_file_count": meta.get("bundle_file_count"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/asr_deploy_bundle.tar.gz"),
        help="Destination .tar.gz path (kept outside git repo)",
    )
    args = parser.parse_args()
    stats = export_deploy_bundle(args.out)
    print(
        f"Exported {stats['file_count']} files ({stats['size_bytes']} bytes, "
        f"sha256={stats['sha256']}, content_sha256={stats['bundle_content_sha256']}, "
        f"commit={stats['git_commit']}, dirty={stats['git_dirty']}) -> {stats['out_path']}"
    )


if __name__ == "__main__":
    main()
