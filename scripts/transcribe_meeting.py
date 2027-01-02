"""Offline local M4 meeting transcription, review, and export CLI (P-009C v0.1)."""

from __future__ import annotations

import argparse
import copy
import errno
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark import default_hf_home, load_dotenv
from src.app.ingest import SUPPORTED_AUDIO_EXTENSIONS, ingest_audio, is_canonical_pcm16_wav, sha256_file
from src.app.server import create_review_server
from src.app.session import (
    FORMAT_EXTENSIONS,
    VALID_EXPORT_FORMATS,
    VALID_LAYERS,
    assert_not_gt_path,
    build_session,
    compute_workload_stats,
    load_session,
    save_session_atomic,
    write_export,
)
from src.eval.provenance import collect_provenance
from src.pipeline.fast import run_cohere_senko

_VERSION_TAG_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_version_tag(tag: str | None) -> str:
    if tag is None:
        return "v1"
    cleaned = tag.strip()
    if not cleaned or not _VERSION_TAG_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid --version-tag {tag!r}; use only A-Z, a-z, 0-9, '.', '_', '-'")
    return cleaned


def _write_json_atomic(path: Path, data: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output JSON already exists (pass --overwrite or --version-tag): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".raw_", suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _can_reuse_existing_wav(wav_path: Path, ref_session_path: Path, input_sha: str) -> tuple[bool, float]:
    if not wav_path.is_file() or not ref_session_path.is_file():
        return False, 0.0
    ok, dur = is_canonical_pcm16_wav(wav_path)
    if not ok:
        return False, 0.0
    try:
        ref_sess = load_session(ref_session_path)
    except Exception:
        return False, 0.0
    src = ref_sess.get("source") or {}
    if src.get("input_sha256") != input_sha:
        return False, 0.0
    if src.get("wav_sha256") != sha256_file(wav_path):
        return False, 0.0
    return True, dur


def _other_sessions_using_wav(out_dir: Path, wav_filename: str, exclude_session: Path) -> list[Path]:
    """Find other saved session JSON files in ``out_dir`` that reference ``wav_filename``."""
    excluded = exclude_session.resolve(strict=False)
    refs: list[Path] = []
    if not out_dir.is_dir():
        return refs
    for cand in sorted(out_dir.glob("session*.json")):
        if cand.resolve(strict=False) == excluded:
            continue
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            # Fail closed if another session file cannot be inspected cleanly.
            refs.append(cand)
            continue
        if isinstance(data, dict) and (data.get("source") or {}).get("wav_filename") == wav_filename:
            refs.append(cand)
    return refs


def _build_replay_settings_and_provenance(
    bench_res: dict[str, Any],
    source_meta: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate replay JSON against audio metadata and preserve reported settings without fabrication."""
    if not isinstance(bench_res, dict) or not isinstance(bench_res.get("turns"), list):
        raise ValueError("Replay benchmark JSON must be an object containing a list under 'turns'")

    audio_dur = float(source_meta["audio_seconds"])
    if bench_res.get("audio_seconds") is not None:
        raw_dur = bench_res["audio_seconds"]
        if isinstance(raw_dur, bool) or not isinstance(raw_dur, (int, float)) or not math.isfinite(float(raw_dur)):
            raise ValueError(f"Replay benchmark JSON has invalid audio_seconds: {raw_dur!r}")
        if abs(float(raw_dur) - audio_dur) > 0.05:
            raise ValueError(
                f"Replay benchmark JSON audio_seconds ({float(raw_dur):.4f}s) does not match input audio ({audio_dur:.4f}s)"
            )

    raw_prov = bench_res.get("provenance")
    prov_dict = raw_prov if isinstance(raw_prov, dict) else {}
    bench_audio_sha = prov_dict.get("audio_sha256")
    if isinstance(bench_audio_sha, str) and bench_audio_sha.strip():
        expected_shas = {source_meta["wav_sha256"], source_meta["input_sha256"]}
        if bench_audio_sha.strip() not in expected_shas:
            raise ValueError("Replay benchmark JSON provenance.audio_sha256 does not match input/WAV audio")
        replay_audio_verification = "verified_sha256"
    else:
        replay_audio_verification = "unverified_missing_audio_sha256"

    eff_cfg = prov_dict.get("effective_config") if isinstance(prov_dict.get("effective_config"), dict) else {}

    def _pick(key: str) -> Any:
        if key in bench_res:
            return bench_res[key]
        if key in eff_cfg:
            return eff_cfg[key]
        return None

    segments = _pick("senko_segments")
    if segments is None:
        segments = _pick("senko_segments_mode")
    settings: dict[str, Any] = {
        "backend": _pick("backend"),
        "transcript_mode": _pick("transcript_mode"),
        "senko_segments": segments,
        "senko_mer_cos": _pick("senko_mer_cos"),
        "senko_device": bench_res.get("senko_device_used") or _pick("senko_device"),
        "cohere_guard": _pick("cohere_guard"),
        "source_mode": "replay_from_benchmark_json",
        "replay_audio_verification": replay_audio_verification,
        "allow_online": False,
    }
    if prov_dict:
        provenance = copy.deepcopy(prov_dict)
    else:
        provenance = {
            "replay_source_provenance_missing": True,
            "replay_audio_verification": replay_audio_verification,
        }
    return settings, provenance


def _cmd_run(args: argparse.Namespace) -> int:
    load_dotenv()
    if not os.environ.get("HF_HOME"):
        os.environ["HF_HOME"] = default_hf_home()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if not args.audio.exists() or not args.audio.is_file():
        raise ValueError(f"Input audio file does not exist or is not a file: {args.audio}")
    ext = args.audio.suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise ValueError(f"Unsupported audio format {ext!r}; expected one of: {allowed}")

    version_tag = _validate_version_tag(args.version_tag)
    out_dir = args.out_dir.resolve()
    session_name = "session.json" if args.version_tag is None else f"session_{version_tag}.json"
    session_path = out_dir / session_name
    assert_not_gt_path(session_path)
    if session_path.exists() and not args.overwrite:
        raise FileExistsError(f"Session file already exists (pass --overwrite or --version-tag): {session_path}")

    raw_out_path = out_dir / (
        "benchmark_raw.json" if args.version_tag is None else f"benchmark_raw_{version_tag}.json"
    )
    if args.from_benchmark_json is None and raw_out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Benchmark JSON already exists (pass --overwrite or --version-tag): {raw_out_path}")

    input_sha = sha256_file(args.audio)
    base_wav = out_dir / "normalized_16k.wav"
    base_sess = out_dir / "session.json"
    can_reuse_base, base_dur = _can_reuse_existing_wav(base_wav, base_sess, input_sha)

    if args.version_tag is not None and base_wav.exists() and not can_reuse_base:
        wav_path = out_dir / f"normalized_16k_{version_tag}.wav"
    else:
        wav_path = base_wav

    reusing_wav = wav_path == base_wav and can_reuse_base and (
        args.from_benchmark_json is not None or args.version_tag is not None
    )

    targets = [session_path]
    if args.from_benchmark_json is None:
        targets.append(raw_out_path)
    if not reusing_wav:
        targets.append(wav_path)
    for target in targets:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Expected a regular output file: {target.name}")
        if target.exists() and target.samefile(args.audio):
            raise ValueError("Refusing to replace the original audio")

    if not reusing_wav and wav_path.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output WAV already exists (pass --overwrite or --version-tag): {wav_path}")
        dependents = _other_sessions_using_wav(out_dir, wav_path.name, exclude_session=session_path)
        if dependents:
            dep_names = ", ".join(p.name for p in dependents)
            raise FileExistsError(
                f"Refusing to overwrite {wav_path.name}: still referenced by [{dep_names}]; "
                "use --version-tag <tag> to save a separate versioned WAV"
            )

    # Validate replay JSON structure upfront before creating output directory/staging work.
    bench_res_preloaded: dict[str, Any] | None = None
    if args.from_benchmark_json is not None:
        parsed_replay = json.loads(args.from_benchmark_json.read_text(encoding="utf-8"))
        if not isinstance(parsed_replay, dict) or not isinstance(parsed_replay.get("turns"), list):
            raise ValueError("Replay benchmark JSON must be an object containing a list under 'turns'")
        bench_res_preloaded = parsed_replay

    out_dir_existed = out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".p009c_stage_", dir=str(out_dir)))
    staged_wav: Path | None = None
    staged_raw: Path | None = None
    keep_stage = False

    try:
        if reusing_wav:
            work_wav = wav_path
            source_meta = {
                "input_filename": args.audio.name,
                "input_sha256": input_sha,
                "input_format": ext.lstrip("."),
                "wav_filename": wav_path.name,
                "wav_sha256": sha256_file(wav_path),
                "audio_seconds": base_dur,
                "sample_rate": 16000,
                "channels": 1,
                "sample_width_bytes": 2,
                "source_preserved_readonly": True,
            }
        else:
            staged_wav = stage_dir / wav_path.name
            source_meta = ingest_audio(
                args.audio,
                staged_wav,
                ffmpeg_bin=args.ffmpeg_bin,
                overwrite=True,
            )
            source_meta["wav_filename"] = wav_path.name
            work_wav = staged_wav

        if bench_res_preloaded is not None:
            bench_res = bench_res_preloaded
            settings, provenance = _build_replay_settings_and_provenance(bench_res, source_meta)
        else:
            settings = {
                "backend": "cohere-2b-senko",
                "transcript_mode": "verbatim",
                "senko_segments": "merged",
                "senko_mer_cos": args.senko_mer_cos,
                "senko_device": args.senko_device,
                "cohere_guard": False,
                "source_mode": "live_offline_inference",
                "replay_audio_verification": "live_inference",
                "allow_online": False,
            }
            bench_res = run_cohere_senko(
                work_wav,
                backend="cohere-2b-senko",
                transcript_mode="verbatim",
                senko_segments="merged",
                senko_mer_cos=args.senko_mer_cos,
                local_files_only=True,
                senko_device=args.senko_device,
                cohere_guard=None,
            )
            staged_raw = stage_dir / raw_out_path.name
            _write_json_atomic(staged_raw, bench_res, overwrite=True)
            provenance = collect_provenance(
                repo_root=REPO_ROOT,
                audio_path=work_wav,
                effective_config=settings,
                model_revisions=bench_res.get("models"),
                device=bench_res.get("senko_device_used") or args.senko_device,
            )

        protected = [t for t in (args.protect_term or []) if t]
        session = build_session(
            benchmark_result=bench_res,
            source_meta=source_meta,
            settings=settings,
            provenance=provenance,
            protected_terms=protected,
            version_tag=version_tag,
        )
        staged_sess = stage_dir / session_path.name
        save_session_atomic(session, staged_sess, overwrite=True)

        # Publish the session last. Keep backups until all moves succeed.
        published: list[tuple[Path, Path | None]] = []
        try:
            for staged in (staged_wav, staged_raw, staged_sess):
                if staged is None:
                    continue
                dest = out_dir / staged.name
                backup = None
                if dest.exists():
                    if not args.overwrite:
                        raise FileExistsError(f"Output already exists: {dest.name}")
                    backup = stage_dir / (dest.name + ".previous")
                    try:
                        os.link(dest, backup)
                    except OSError as exc:
                        if exc.errno not in {
                            errno.EXDEV, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
                            errno.EPERM, errno.EACCES,
                        }:
                            raise
                        shutil.copy2(dest, backup)
                os.replace(staged, dest)
                published.append((dest, backup))
        except BaseException:
            for dest, backup in reversed(published):
                try:
                    if backup is None:
                        dest.unlink(missing_ok=True)
                    else:
                        os.replace(backup, dest)
                except OSError:
                    keep_stage = True
            if keep_stage:
                raise RuntimeError(f"Rollback incomplete. Recovery files retained in {stage_dir}")
            raise
    finally:
        if not keep_stage:
            shutil.rmtree(stage_dir, ignore_errors=True)
        if not out_dir_existed and out_dir.exists():
            try:
                out_dir.rmdir()
            except OSError:
                pass

    summary = {
        "session_path": str(session_path),
        "wav_path": str(wav_path),
        "audio_seconds": source_meta["audio_seconds"],
        "turn_count": len(session["turns"]),
        "speaker_count": len(session["speakers"]),
        "display_status": session["settings"]["display_status"],
        "display_converter": session["settings"]["display_converter"],
        "display_warning": session["settings"]["display_warning"],
        "processing_seconds": bench_res.get("processing_seconds"),
        "setup_seconds": bench_res.get("setup_seconds"),
        "rtf": (
            round(float(bench_res["processing_seconds"]) / float(source_meta["audio_seconds"]), 6)
            if bench_res.get("processing_seconds") is not None and source_meta["audio_seconds"] > 0
            else None
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def resolve_review_audio_path(session_json: Path, audio_arg: Path | None) -> Path:
    sess = load_session(session_json)
    src = sess.get("source") or {}
    wav_filename = src.get("wav_filename")
    if audio_arg is not None:
        audio_path = audio_arg
    else:
        if not isinstance(wav_filename, str) or not wav_filename.strip():
            raise ValueError("Session JSON is missing source.wav_filename; pass --audio explicitly")
        audio_path = session_json.resolve().parent / wav_filename
    if not audio_path.is_file():
        raise FileNotFoundError(f"Review audio file not found: {audio_path}")
    expected_sha = src.get("wav_sha256")
    if isinstance(expected_sha, str) and expected_sha:
        actual_sha = sha256_file(audio_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Review audio SHA-256 mismatch for {audio_path.name}: expected {expected_sha}, got {actual_sha}"
            )
    return audio_path


def _cmd_review(args: argparse.Namespace) -> int:
    audio_path = resolve_review_audio_path(args.session_json, args.audio)
    server = create_review_server(
        args.session_json,
        audio_path,
        host=args.host,
        port=args.port,
        title=args.title,
    )
    host, port = server.server_address[:2]
    print(f"Review server running at http://{host}:{port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    session = load_session(args.session_json)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[dict[str, Any]] = []
    for fmt in args.formats:
        ext = FORMAT_EXTENSIONS[fmt]
        out_path = out_dir / f"{args.session_json.stem}.{args.layer}.{ext}"
        nbytes = write_export(session, out_path, layer=args.layer, fmt=fmt, overwrite=args.overwrite)
        written.append({"format": fmt, "layer": args.layer, "path": str(out_path), "bytes": nbytes})
    print(json.dumps({"exports": written}, ensure_ascii=False, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    session = load_session(args.session_json)
    report = {
        "schema_version": session["schema_version"],
        "version_tag": session.get("version_tag"),
        "source": session["source"],
        "display_converter": session["settings"].get("display_converter"),
        "display_status": session["settings"].get("display_status"),
        "display_warning": session["settings"].get("display_warning"),
        "workload_stats": compute_workload_stats(session),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Ingest audio offline and produce a three-layer session JSON")
    p_run.add_argument("audio", type=Path, help="Source M4A, WAV, or MP3 (kept strictly read-only)")
    p_run.add_argument("--out-dir", type=Path, required=True, help="Output directory for WAV and session JSON")
    p_run.add_argument("--version-tag", type=str, default=None, help="Save as session_<tag>.json without overwriting")
    p_run.add_argument("--senko-device", choices=("auto", "coreml", "cuda", "cpu"), default="coreml")
    p_run.add_argument("--senko-mer-cos", type=float, default=0.81)
    p_run.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    p_run.add_argument("--protect-term", action="append", default=[], help="Literal term preserved verbatim by display layer")
    p_run.add_argument(
        "--from-benchmark-json",
        type=Path,
        default=None,
        help="Offline replay mode: build session from an existing benchmark JSON without running models",
    )
    p_run.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output files")
    p_run.set_defaults(func=_cmd_run)

    p_rev = sub.add_parser("review", help="Launch loopback-only 127.0.0.1 local review UI")
    p_rev.add_argument("session_json", type=Path)
    p_rev.add_argument(
        "--audio",
        type=Path,
        required=False,
        default=None,
        help="Optional normalized 16 kHz WAV path (defaults to session source.wav_filename and verifies wav_sha256)",
    )
    p_rev.add_argument("--host", type=str, default="127.0.0.1")
    p_rev.add_argument("--port", type=int, default=8765)
    p_rev.add_argument("--title", type=str, default="P-009C 本機會議逐字稿校對")
    p_rev.set_defaults(func=_cmd_review)

    p_exp = sub.add_parser("export", help="Export a selected layer to TXT, Markdown, SRT, and/or JSON")
    p_exp.add_argument("session_json", type=Path)
    p_exp.add_argument("--layer", choices=VALID_LAYERS, default="edited")
    p_exp.add_argument("--formats", nargs="+", choices=VALID_EXPORT_FORMATS, default=list(VALID_EXPORT_FORMATS))
    p_exp.add_argument("--out-dir", type=Path, required=True)
    p_exp.add_argument("--overwrite", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    p_ins = sub.add_parser("inspect", help="Validate session JSON and print workload summary")
    p_ins.add_argument("session_json", type=Path)
    p_ins.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
