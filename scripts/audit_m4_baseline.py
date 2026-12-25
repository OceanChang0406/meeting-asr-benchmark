"""Offline CLI for M4 baseline inventory, rescoring, Guard pairing, and missed-speaker diagnosis."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.baseline_audit import (
    aggregate_speaker_diagnostics,
    build_reuse_metadata,
    compare_manifests,
    diagnose_missed_speakers,
    evaluate_guard_batches,
    inventory_predictions,
    list_prediction_json_files,
    render_guard_markdown,
    render_inventory_markdown,
    render_rescore_markdown,
    render_speakers_markdown,
    rescore_baseline_batch,
    validate_guard_output_plan,
    validate_rescore_output_plan,
    validate_safe_filename_component,
    verify_manifest_files,
    write_sha256sums,
)


def _parse_labeled_dir(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        path = Path(spec)
        label = path.name
    else:
        label, raw = spec.split("=", 1)
        label = label.strip()
        if not label or not raw.strip():
            raise argparse.ArgumentTypeError(f"Expected LABEL=DIR, got: {spec!r}")
        path = Path(raw.strip())
    try:
        validate_safe_filename_component(label, kind="batch label")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return label, path


def _require_existing_file(parser: argparse.ArgumentParser, path: Path, flag: str) -> None:
    if not path.is_file():
        parser.error(f"Required input file for {flag} does not exist: {path}")


def _require_existing_dir(parser: argparse.ArgumentParser, path: Path, flag: str) -> None:
    if not path.is_dir():
        parser.error(f"Required input directory for {flag} does not exist: {path}")


def _validate_unique_guard_labels(
    parser: argparse.ArgumentParser,
    off_label: str,
    on_batches: list[tuple[str, Path]],
    confirm_batches: list[tuple[str, Path]],
) -> None:
    try:
        validate_safe_filename_component(off_label, kind="--off-label")
    except ValueError as exc:
        parser.error(str(exc))
    seen_cf: dict[str, str] = {off_label.casefold(): off_label}
    for label, _ in list(on_batches) + list(confirm_batches):
        cf = label.casefold()
        if cf in seen_cf:
            parser.error(
                f"Case-insensitive duplicate Guard batch label across OFF/ON/confirmation batches: "
                f"{label!r} collides with {seen_cf[cf]!r}"
            )
        seen_cf[cf] = label


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--manifest", type=Path, required=True, help="Primary manifest.json path")
        p.add_argument("--compare-manifest", type=Path, default=None, help="Optional secondary manifest.json path")
        p.add_argument("--data-root", type=Path, required=True, help="Root directory for wav_relpath and gt_relpath")
        p.add_argument("--out-dir", type=Path, required=True, help="Empty output directory (created if absent)")
        p.add_argument("--slices", nargs="*", default=None, help="Optional slice_name filter")
        p.add_argument("--collar", type=float, default=0.25, help="DER forgiveness collar in seconds (default: 0.25)")
        p.add_argument(
            "--write-sha256sums",
            action="store_true",
            help="Write SHA256SUMS.txt covering all files generated in --out-dir",
        )

    p_inv = sub.add_parser("inventory", help="A-01: compare manifests, verify WAV/GT SHA-256, and inventory predictions")
    _add_common(p_inv)
    p_inv.add_argument(
        "--results-dir",
        type=_parse_labeled_dir,
        action="append",
        default=[],
        help="Prediction directory as LABEL=DIR (repeatable)",
    )

    p_rescore = sub.add_parser("rescore", help="A-02: rescore baseline predictions via scripts/score.py")
    _add_common(p_rescore)
    p_rescore.add_argument("--results-dir", type=Path, required=True, help="Baseline predictions directory")

    p_guard = sub.add_parser("guard", help="A-03: pair Guard OFF/ON & confirmation batches with hash-based score reuse")
    _add_common(p_guard)
    p_guard.add_argument("--off-dir", type=Path, required=True, help="Guard OFF predictions directory")
    p_guard.add_argument("--off-label", type=str, default="off", help="Batch label for OFF directory")
    p_guard.add_argument(
        "--on-batch",
        type=_parse_labeled_dir,
        action="append",
        default=[],
        help="Primary Guard ON batch as LABEL=DIR (repeatable)",
    )
    p_guard.add_argument(
        "--confirm-batch",
        type=_parse_labeled_dir,
        action="append",
        default=[],
        help="Confirmation rerun Guard ON batch as LABEL=DIR (repeatable; marked non-independent)",
    )

    p_spk = sub.add_parser("speakers", help="A-04: missed and short-speaker diagnosis by stage and duration bucket")
    _add_common(p_spk)
    p_spk.add_argument("--results-dir", type=Path, required=True, help="Predictions directory")
    p_spk.add_argument(
        "--backend-filter",
        type=str,
        default="cohere-2b-senko",
        help="Backend name filter (default: cohere-2b-senko; pass '' for all)",
    )

    p_all = sub.add_parser("all", help="Run A-01, A-02, optional A-03, A-04, and A-06 into a fresh output directory")
    _add_common(p_all)
    p_all.add_argument("--results-dir", type=Path, required=True, help="Baseline predictions directory")
    p_all.add_argument("--off-dir", type=Path, default=None, help="Optional Guard OFF directory for A-03")
    p_all.add_argument("--off-label", type=str, default="r2_off", help="Batch label for OFF directory")
    p_all.add_argument(
        "--on-batch",
        type=_parse_labeled_dir,
        action="append",
        default=[],
        help="Primary Guard ON batch as LABEL=DIR (repeatable)",
    )
    p_all.add_argument(
        "--confirm-batch",
        type=_parse_labeled_dir,
        action="append",
        default=[],
        help="Confirmation rerun Guard ON batch as LABEL=DIR (repeatable; marked non-independent)",
    )
    p_all.add_argument(
        "--speaker-backend",
        type=str,
        default="cohere-2b-senko",
        help="Backend filter for A-04 speaker diagnosis (default: cohere-2b-senko)",
    )
    return parser


def _run_speakers(
    inventory: dict[str, Any],
    manifest_ver: dict[str, Any],
    data_root: Path,
    backend_filter: str,
) -> dict[str, Any]:
    by_name = manifest_ver["by_name"]
    slice_reports: list[dict[str, Any]] = []
    for rec in inventory["valid"]:
        if backend_filter and rec["backend"] != backend_filter:
            continue
        slice_name = str(rec["slice_name"])
        gt_path = data_root / str(by_name[slice_name]["gt_relpath"])
        gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
        pred_data = json.loads(Path(rec["path"]).read_text(encoding="utf-8"))
        slice_reports.append(diagnose_missed_speakers(gt_data, pred_data, slice_name=slice_name))
    return aggregate_speaker_diagnostics(slice_reports)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.collar) or args.collar < 0:
        parser.error("--collar must be finite and >= 0")
    # Check report and checksum destinations before writing any scores.
    out = args.out_dir
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        parser.error("--out-dir must be a new or empty directory, not a symlink")

    _require_existing_file(parser, args.manifest, "--manifest")
    _require_existing_dir(parser, args.data_root, "--data-root")

    if args.command == "inventory":
        for label, d in args.results_dir:
            _require_existing_dir(parser, d, f"--results-dir ({label})")
    elif args.command in ("rescore", "speakers"):
        _require_existing_dir(parser, args.results_dir, "--results-dir")
    elif args.command == "guard":
        _require_existing_dir(parser, args.off_dir, "--off-dir")
        for label, d in args.on_batch:
            _require_existing_dir(parser, d, f"--on-batch ({label})")
        for label, d in args.confirm_batch:
            _require_existing_dir(parser, d, f"--confirm-batch ({label})")
        _validate_unique_guard_labels(parser, args.off_label, args.on_batch, args.confirm_batch)
    elif args.command == "all":
        _require_existing_dir(parser, args.results_dir, "--results-dir")
        if args.off_dir is not None:
            _require_existing_dir(parser, args.off_dir, "--off-dir")
            for label, d in args.on_batch:
                _require_existing_dir(parser, d, f"--on-batch ({label})")
            for label, d in args.confirm_batch:
                _require_existing_dir(parser, d, f"--confirm-batch ({label})")
            _validate_unique_guard_labels(parser, args.off_label, args.on_batch, args.confirm_batch)
        elif args.on_batch or args.confirm_batch:
            parser.error("--on-batch/--confirm-batch require --off-dir")

    slice_filter = set(args.slices) if args.slices else None

    manifest_cmp = compare_manifests(args.manifest, args.compare_manifest)
    manifest_data = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_ver = verify_manifest_files(manifest_data, args.data_root)

    if args.command == "inventory":
        inventories = [
            inventory_predictions(
                list_prediction_json_files(d),
                manifest_ver,
                batch_label=label,
                slice_filter=slice_filter,
            )
            for label, d in args.results_dir
        ]
        args.out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(
            args.out_dir / "a01_inventory.json",
            {
                "manifest_comparison": manifest_cmp,
                "manifest_verification": manifest_ver,
                "batches": inventories,
            },
        )
        _write_text(
            args.out_dir / "a01_inventory.md",
            render_inventory_markdown(manifest_cmp, manifest_ver, inventories),
        )

    elif args.command == "rescore":
        inv = inventory_predictions(
            list_prediction_json_files(args.results_dir),
            manifest_ver,
            batch_label="baseline",
            slice_filter=slice_filter,
        )
        try:
            validate_rescore_output_plan(inv, args.out_dir / "a02_scores")
        except (ValueError, FileExistsError) as exc:
            parser.error(str(exc))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        rescore = rescore_baseline_batch(
            inv,
            manifest_ver,
            args.data_root,
            args.out_dir / "a02_scores",
            collar=args.collar,
            repo_root=REPO_ROOT,
        )
        _write_json(args.out_dir / "a02_rescore.json", rescore)
        _write_text(args.out_dir / "a02_rescore.md", render_rescore_markdown(rescore))

    elif args.command == "guard":
        off_inv = inventory_predictions(
            list_prediction_json_files(args.off_dir),
            manifest_ver,
            batch_label=args.off_label,
            slice_filter=slice_filter,
        )
        on_batches: list[tuple[str, dict[str, Any], bool]] = []
        for label, d in args.on_batch:
            on_batches.append(
                (
                    label,
                    inventory_predictions(
                        list_prediction_json_files(d),
                        manifest_ver,
                        batch_label=label,
                        slice_filter=slice_filter,
                    ),
                    False,
                )
            )
        for label, d in args.confirm_batch:
            on_batches.append(
                (
                    label,
                    inventory_predictions(
                        list_prediction_json_files(d),
                        manifest_ver,
                        batch_label=label,
                        slice_filter=slice_filter,
                    ),
                    True,
                )
            )
        try:
            validate_guard_output_plan(off_inv, on_batches, args.out_dir / "a03_scores")
        except (ValueError, FileExistsError) as exc:
            parser.error(str(exc))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        guard_report = evaluate_guard_batches(
            off_inventory=off_inv,
            on_batches=on_batches,
            manifest_verification=manifest_ver,
            data_root=args.data_root,
            out_scores_dir=args.out_dir / "a03_scores",
            collar=args.collar,
            repo_root=REPO_ROOT,
        )
        _write_json(args.out_dir / "a03_guard.json", guard_report)
        _write_text(args.out_dir / "a03_guard.md", render_guard_markdown(guard_report))

    elif args.command == "speakers":
        inv = inventory_predictions(
            list_prediction_json_files(args.results_dir),
            manifest_ver,
            batch_label="baseline",
            slice_filter=slice_filter,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        spk_report = _run_speakers(inv, manifest_ver, args.data_root, args.backend_filter)
        _write_json(args.out_dir / "a04_speakers.json", spk_report)
        _write_text(args.out_dir / "a04_speakers.md", render_speakers_markdown(spk_report))

    elif args.command == "all":
        base_inv = inventory_predictions(
            list_prediction_json_files(args.results_dir),
            manifest_ver,
            batch_label="baseline",
            slice_filter=slice_filter,
        )
        all_invs = [base_inv]
        all_records = list(base_inv["records"])

        off_inv = None
        on_batches = []
        if args.off_dir is not None:
            off_inv = inventory_predictions(
                list_prediction_json_files(args.off_dir),
                manifest_ver,
                batch_label=args.off_label,
                slice_filter=slice_filter,
            )
            all_invs.append(off_inv)
            all_records.extend(off_inv["records"])
            for label, d in args.on_batch:
                inv_b = inventory_predictions(
                    list_prediction_json_files(d),
                    manifest_ver,
                    batch_label=label,
                    slice_filter=slice_filter,
                )
                all_invs.append(inv_b)
                all_records.extend(inv_b["records"])
                on_batches.append((label, inv_b, False))
            for label, d in args.confirm_batch:
                inv_b = inventory_predictions(
                    list_prediction_json_files(d),
                    manifest_ver,
                    batch_label=label,
                    slice_filter=slice_filter,
                )
                all_invs.append(inv_b)
                all_records.extend(inv_b["records"])
                on_batches.append((label, inv_b, True))

        # Validate BOTH rescore and guard output plans BEFORE writing any a02_scores or a03_scores files.
        try:
            validate_rescore_output_plan(base_inv, args.out_dir / "a02_scores")
            if off_inv is not None:
                validate_guard_output_plan(off_inv, on_batches, args.out_dir / "a03_scores")
        except (ValueError, FileExistsError) as exc:
            parser.error(str(exc))

        args.out_dir.mkdir(parents=True, exist_ok=True)
        rescore = rescore_baseline_batch(
            base_inv,
            manifest_ver,
            args.data_root,
            args.out_dir / "a02_scores",
            collar=args.collar,
            repo_root=REPO_ROOT,
        )
        _write_json(args.out_dir / "a02_rescore.json", rescore)
        _write_text(args.out_dir / "a02_rescore.md", render_rescore_markdown(rescore))

        if off_inv is not None:
            guard_report = evaluate_guard_batches(
                off_inventory=off_inv,
                on_batches=on_batches,
                manifest_verification=manifest_ver,
                data_root=args.data_root,
                out_scores_dir=args.out_dir / "a03_scores",
                collar=args.collar,
                repo_root=REPO_ROOT,
            )
            _write_json(args.out_dir / "a03_guard.json", guard_report)
            _write_text(args.out_dir / "a03_guard.md", render_guard_markdown(guard_report))

        _write_json(
            args.out_dir / "a01_inventory.json",
            {
                "manifest_comparison": manifest_cmp,
                "manifest_verification": manifest_ver,
                "batches": all_invs,
            },
        )
        _write_text(
            args.out_dir / "a01_inventory.md",
            render_inventory_markdown(manifest_cmp, manifest_ver, all_invs),
        )

        spk_report = _run_speakers(base_inv, manifest_ver, args.data_root, args.speaker_backend)
        _write_json(args.out_dir / "a04_speakers.json", spk_report)
        _write_text(args.out_dir / "a04_speakers.md", render_speakers_markdown(spk_report))

        reuse_meta = build_reuse_metadata(all_records, manifest_data, manifest_ver)
        _write_json(args.out_dir / "a06_reuse_metadata.json", reuse_meta)

    if args.write_sha256sums:
        write_sha256sums(args.out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
