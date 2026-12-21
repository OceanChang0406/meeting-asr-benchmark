"""Write container build-arg Git provenance metadata when .bundle_version.json is absent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.eval.provenance import BUNDLE_VERSION_FILE, compute_bundle_content_sha256


def write_container_provenance(
    app_root: Path,
    *,
    git_commit: str = "",
    git_dirty: str = "",
) -> bool:
    """Write .bundle_version.json only when absent and a non-empty commit SHA is supplied.

    Returns True if a file was written, False if preserved or no verifiable commit was given.
    """
    target = app_root / BUNDLE_VERSION_FILE
    if target.exists():
        return False

    commit = git_commit.strip()
    if not commit:
        return False
    if any(ch.isspace() for ch in commit):
        raise ValueError(f"Invalid git_commit value containing whitespace: {git_commit!r}")

    dirty_norm = git_dirty.strip().lower()
    if dirty_norm == "true":
        dirty_val: bool | None = True
    elif dirty_norm == "false":
        dirty_val = False
    elif dirty_norm == "":
        dirty_val = None
    else:
        raise ValueError(f"Invalid git_dirty value {git_dirty!r}; expected 'true', 'false', or empty")

    digest, count = compute_bundle_content_sha256(app_root)
    payload = {
        "bundle_content_sha256": digest,
        "bundle_file_count": count,
        "git_commit": commit,
        "git_dirty": dirty_val,
        "source": "docker_build_arg",
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-root", type=Path, default=Path("/app"))
    parser.add_argument("--git-commit", type=str, default="")
    parser.add_argument("--git-dirty", type=str, default="")
    args = parser.parse_args(argv)
    write_container_provenance(
        args.app_root,
        git_commit=args.git_commit,
        git_dirty=args.git_dirty,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
