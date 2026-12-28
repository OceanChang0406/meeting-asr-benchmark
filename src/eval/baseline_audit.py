"""Offline CPU-only baseline audit, rescoring aggregation, Guard pairing, and speaker diagnostics.

This module contains generic, path-agnostic utilities for:
- Manifest comparison and SHA-256 verification (WAV/GT) with mismatch/duplicate isolation.
- Rescoring predictions via ``scripts/score.py`` and auditing old-vs-new metric deltas,
  including unassigned non-event normalized character counts.
- Pairing Guard OFF/ON batches by slice, backend, and verifiable non-guard configuration,
  with exact-hash score reuse mapping and confirmation-rerun non-independence tracking.
- Per-stage missed/short-speaker diagnosis (GT, ``diarization_raw``, ``diarization_merged``,
  and final transcript turns) with same-speaker interval merging and whole-clip 1-to-1
  maximum-time-overlap assignment.
- Extracting reuse provenance metadata without fabricating missing fields.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.alignment.aligner import is_non_speech_event
from src.eval.metrics import (
    _group_normalized_text_by_speaker,
    load_diarization_turns_from_benchmark_json,
    load_turns_from_benchmark_json,
    normalize_eval_text,
)
from src.eval.provenance import compute_file_sha256, resolve_git_provenance

REPO_ROOT = Path(__file__).resolve().parents[2]

_SAFE_FILENAME_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_safe_filename_component(value: str, *, kind: str = "batch label") -> str:
    """Validate that ``value`` is a single safe filename component with no path traversal."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"Invalid {kind}: must be a non-empty string without leading/trailing whitespace ({value!r})")
    if value in {".", ".."} or ".." in value:
        raise ValueError(f"Invalid {kind}: parent directory reference is forbidden ({value!r})")
    if any(sep in value for sep in ("/", "\\", ":", "\x00")):
        raise ValueError(f"Invalid {kind}: path separators or control characters are forbidden ({value!r})")
    p = Path(value)
    if p.is_absolute() or p.name != value or len(p.parts) != 1:
        raise ValueError(f"Invalid {kind}: must be a single relative filename component ({value!r})")
    if not _SAFE_FILENAME_COMPONENT_RE.match(value):
        raise ValueError(f"Invalid {kind}: only [A-Za-z0-9._-] starting with alphanumeric allowed ({value!r})")
    return value


def _validate_score_destination(
    out_scores_dir: Path,
    filename: str,
    *,
    seen_destinations: dict[tuple[Path, str], tuple[str, str]],
    source_key: tuple[str, str],
    existing_names_cf: set[str] | None = None,
) -> Path:
    """Verify ``filename`` stays inside ``out_scores_dir``, has no case-insensitive collision, and does not exist."""
    validate_safe_filename_component(filename, kind="score filename")
    root_resolved = out_scores_dir.resolve()
    raw_dest = out_scores_dir / filename
    dest_key = (root_resolved, filename.casefold())
    prev = seen_destinations.get(dest_key)
    if prev is not None and prev != source_key:
        raise ValueError(
            f"Case-insensitive score output filename collision for {filename!r}: {prev!r} vs {source_key!r}"
        )
    if raw_dest.is_symlink() or raw_dest.exists() or (
        existing_names_cf is not None and filename.casefold() in existing_names_cf
    ):
        raise FileExistsError(
            f"Refusing to overwrite pre-existing score file or symlink: {raw_dest}"
        )
    dest = raw_dest.resolve()
    if dest.parent != root_resolved or not dest.is_relative_to(root_resolved):
        raise ValueError(f"Score output path escapes destination directory: {filename!r}")
    seen_destinations[dest_key] = source_key
    return raw_dest


def _existing_dir_names_casefold(directory: Path) -> set[str]:
    if not directory.is_dir():
        return set()
    return {p.name.casefold() for p in directory.iterdir()}


def validate_rescore_output_plan(
    inventory: dict[str, Any],
    out_scores_dir: Path,
) -> None:
    """Validate all baseline rescore destinations up front (case-insensitive + no overwrites)."""
    seen_dests: dict[tuple[Path, str], tuple[str, str]] = {}
    existing_cf = _existing_dir_names_casefold(out_scores_dir)
    for rec in inventory.get("valid", []):
        pred_path = Path(rec["path"])
        _validate_score_destination(
            out_scores_dir,
            f"{pred_path.stem}.score.json",
            seen_destinations=seen_dests,
            source_key=(str(rec.get("batch", "baseline")), str(rec["file"])),
            existing_names_cf=existing_cf,
        )

SPEAKER_BUCKETS: tuple[tuple[str, float, float | None], ...] = (
    ("<=1s", 0.0, 1.0),
    (">1-5s", 1.0, 5.0),
    (">5s", 5.0, None),
)

_DURATION_TOLERANCE_SECONDS = 0.5


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_bytes(payload.encode("utf-8"))


def get_scorer_identity(repo_root: Path = REPO_ROOT, *, collar: float = 0.25) -> dict[str, Any]:
    """Return cryptographic and Git provenance for the fixed offline scorer."""
    score_script = repo_root / "scripts" / "score.py"
    metrics_module = repo_root / "src" / "eval" / "metrics.py"
    score_sha = compute_file_sha256(score_script)
    metrics_sha = compute_file_sha256(metrics_module)
    git_commit, git_dirty = resolve_git_provenance(repo_root)
    fingerprint = canonical_json_sha256(
        {
            "score_script_sha256": score_sha,
            "metrics_module_sha256": metrics_sha,
            "collar": float(collar),
        }
    )
    return {
        "scorer_script": "scripts/score.py",
        "scorer_script_sha256": score_sha,
        "metrics_module": "src/eval/metrics.py",
        "metrics_module_sha256": metrics_sha,
        "collar": float(collar),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "scorer_fingerprint": fingerprint,
    }


def make_score_reuse_key(
    *,
    prediction_sha256: str,
    gt_sha256: str,
    window_start: float | None,
    window_end: float | None,
    collar: float,
    scorer_fingerprint: str,
) -> str:
    """Compute an exact composite SHA-256 key for safe in-run score report reuse."""
    return canonical_json_sha256(
        {
            "prediction_sha256": prediction_sha256,
            "gt_sha256": gt_sha256,
            "window_start": None if window_start is None else float(window_start),
            "window_end": None if window_end is None else float(window_end),
            "collar": float(collar),
            "scorer_fingerprint": scorer_fingerprint,
        }
    )


def compare_manifests(
    primary_path: Path,
    secondary_path: Path | None = None,
) -> dict[str, Any]:
    """Load primary manifest and optionally compare byte/JSON equality against a secondary copy."""
    primary_sha = compute_file_sha256(primary_path)
    primary_data = json.loads(primary_path.read_text(encoding="utf-8"))
    result: dict[str, Any] = {
        "primary_file": primary_path.name,
        "primary_sha256": primary_sha,
        "secondary_file": secondary_path.name if secondary_path is not None else None,
        "secondary_sha256": None,
        "raw_bytes_identical": None,
        "parsed_json_identical": None,
        "differences": [],
        "slice_count": len(primary_data.get("slices", [])) if isinstance(primary_data, dict) else 0,
    }
    if secondary_path is None:
        return result

    if not secondary_path.is_file():
        result["raw_bytes_identical"] = False
        result["parsed_json_identical"] = False
        result["differences"].append("secondary_manifest_missing")
        return result

    secondary_sha = compute_file_sha256(secondary_path)
    secondary_data = json.loads(secondary_path.read_text(encoding="utf-8"))
    result["secondary_sha256"] = secondary_sha
    result["raw_bytes_identical"] = primary_sha == secondary_sha
    result["parsed_json_identical"] = primary_data == secondary_data

    if primary_data != secondary_data:
        p_slices = {s.get("slice_name"): s for s in primary_data.get("slices", []) if isinstance(s, dict)}
        s_slices = {s.get("slice_name"): s for s in secondary_data.get("slices", []) if isinstance(s, dict)}
        for name in sorted(set(p_slices) | set(s_slices)):
            if name not in p_slices:
                result["differences"].append(f"extra_in_secondary:{name}")
            elif name not in s_slices:
                result["differences"].append(f"missing_in_secondary:{name}")
            elif p_slices[name] != s_slices[name]:
                result["differences"].append(f"slice_mismatch:{name}")
        if not result["differences"]:
            result["differences"].append("top_level_metadata_mismatch")
    return result


def verify_manifest_files(manifest: dict[str, Any], data_root: Path) -> dict[str, Any]:
    """Verify WAV and GT SHA-256 digests referenced by ``wav_relpath`` and ``gt_relpath``."""
    raw_slices = manifest.get("slices", [])
    seen_counts: dict[str, int] = {}
    for entry in raw_slices:
        if isinstance(entry, dict) and entry.get("slice_name"):
            name = str(entry["slice_name"])
            seen_counts[name] = seen_counts.get(name, 0) + 1

    slices_out: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    issues: list[dict[str, Any]] = []

    for idx, entry in enumerate(raw_slices):
        if not isinstance(entry, dict) or not entry.get("slice_name"):
            issues.append({"kind": "invalid_manifest_entry", "index": idx})
            continue
        name = str(entry["slice_name"])
        wav_rel = entry.get("wav_relpath")
        gt_rel = entry.get("gt_relpath")
        wav_expected = entry.get("wav_sha256")
        gt_expected = entry.get("gt_sha256")

        wav_path = data_root / str(wav_rel) if wav_rel else None
        gt_path = data_root / str(gt_rel) if gt_rel else None
        wav_exists = bool(wav_path and wav_path.is_file())
        gt_exists = bool(gt_path and gt_path.is_file())
        wav_actual = compute_file_sha256(wav_path) if wav_exists and wav_path else None
        gt_actual = compute_file_sha256(gt_path) if gt_exists and gt_path else None

        wav_match = bool(wav_exists and wav_expected and wav_actual == wav_expected)
        gt_match = bool(gt_exists and gt_expected and gt_actual == gt_expected)

        slice_issues: list[str] = []
        if seen_counts.get(name, 0) > 1:
            slice_issues.append("duplicate_manifest_slice")
        if not wav_exists:
            slice_issues.append("wav_missing")
        elif not wav_match:
            slice_issues.append("wav_sha256_mismatch")
        if not gt_exists:
            slice_issues.append("gt_missing")
        elif not gt_match:
            slice_issues.append("gt_sha256_mismatch")

        gt_speaker_count: int | None = None
        gt_turn_count: int | None = None
        if gt_exists and gt_path is not None:
            try:
                gt_obj = json.loads(gt_path.read_text(encoding="utf-8"))
                gt_turns = load_turns_from_benchmark_json(gt_obj)
                gt_turn_count = len(gt_turns)
                gt_speaker_count = len({t["speaker"] for t in gt_turns if t.get("speaker") is not None})
            except Exception:
                slice_issues.append("gt_unreadable_json")

        status = "ok" if not slice_issues else "isolated_mismatch"
        record = {
            "slice_name": name,
            "purpose": entry.get("purpose"),
            "synthetic_concat": entry.get("synthetic_concat"),
            "session_ids": entry.get("session_ids"),
            "audio_seconds": entry.get("audio_seconds"),
            "manifest_speaker_count": entry.get("speaker_count"),
            "gt_speaker_count": gt_speaker_count,
            "gt_turn_count": gt_turn_count,
            "overlap_seconds": entry.get("overlap_seconds"),
            "overlap_ratio": entry.get("overlap_ratio"),
            "wav_relpath": wav_rel,
            "wav_exists": wav_exists,
            "wav_sha256_expected": wav_expected,
            "wav_sha256_actual": wav_actual,
            "wav_match": wav_match,
            "gt_relpath": gt_rel,
            "gt_exists": gt_exists,
            "gt_sha256_expected": gt_expected,
            "gt_sha256_actual": gt_actual,
            "gt_match": gt_match,
            "status": status,
            "issues": slice_issues,
        }
        slices_out.append(record)
        if name not in by_name:
            by_name[name] = record
        for issue in slice_issues:
            issues.append({"kind": issue, "slice_name": name})

    all_ok = len(slices_out) > 0 and all(s["status"] == "ok" for s in slices_out) and not issues
    return {
        "all_ok": all_ok,
        "slice_count": len(slices_out),
        "ok_count": sum(1 for s in slices_out if s["status"] == "ok"),
        "isolated_count": sum(1 for s in slices_out if s["status"] != "ok"),
        "slices": slices_out,
        "by_name": by_name,
        "issues": issues,
    }


def list_prediction_json_files(directory: Path) -> list[Path]:
    """List prediction JSON files in ``directory``, excluding ``*.score.json``."""
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.name.endswith(".json") and not p.name.endswith(".score.json")
    )


def infer_slice_name(
    pred_path: Path,
    pred_data: dict[str, Any] | None,
    known_slices: list[str],
    wav_stem_to_slice: dict[str, str],
) -> str | None:
    """Infer manifest slice name from filename prefix or recorded audio basename."""
    ordered = sorted(known_slices, key=len, reverse=True)
    stem = pred_path.stem
    for name in ordered:
        if stem == name or stem.startswith(f"{name}_"):
            return name
    if isinstance(pred_data, dict):
        audio_val = pred_data.get("audio")
        if isinstance(audio_val, str) and audio_val.strip():
            audio_stem = Path(audio_val).stem
            if audio_stem in wav_stem_to_slice:
                return wav_stem_to_slice[audio_stem]
            for name in ordered:
                if audio_stem == name:
                    return name
    return None


def extract_guard_enabled(pred_data: dict[str, Any]) -> bool:
    """Return True if prediction records Cohere guard enabled, else False."""
    prov = pred_data.get("provenance")
    if isinstance(prov, dict):
        eff = prov.get("effective_config")
        if isinstance(eff, dict) and "cohere_guard" in eff:
            return bool(eff["cohere_guard"])
    cg = pred_data.get("cohere_guard")
    if isinstance(cg, dict) and "enabled" in cg:
        return bool(cg["enabled"])
    return False


def extract_non_guard_config(pred_data: dict[str, Any]) -> dict[str, Any] | None:
    """Return verifiable non-guard effective_config dict, or None when provenance is absent."""
    prov = pred_data.get("provenance")
    if not isinstance(prov, dict):
        return None
    eff = prov.get("effective_config")
    if not isinstance(eff, dict):
        return None
    return {k: v for k, v in eff.items() if not str(k).startswith("cohere_guard")}


def extract_model_revisions(pred_data: dict[str, Any]) -> dict[str, Any] | None:
    """Return verifiable model revision mapping (provenance preferred, else top-level models)."""
    prov = pred_data.get("provenance")
    if isinstance(prov, dict) and isinstance(prov.get("model_revisions"), dict):
        return dict(prov["model_revisions"])
    models = pred_data.get("models")
    if isinstance(models, dict):
        return dict(models)
    return None


def inventory_predictions(
    pred_paths: list[Path],
    manifest_verification: dict[str, Any],
    *,
    batch_label: str = "baseline",
    slice_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Inventory prediction files, validate against verified manifest, and isolate mismatches/duplicates.

    Never silently skips broken, mismatched, or duplicated inputs, and never claims that
    current input file hashes were verified at original inference time when provenance is absent.
    """
    by_name: dict[str, dict[str, Any]] = manifest_verification.get("by_name", {})
    known_slices = list(by_name.keys())
    wav_stem_to_slice = {
        Path(str(info["wav_relpath"])).stem: name
        for name, info in by_name.items()
        if info.get("wav_relpath")
    }

    records: list[dict[str, Any]] = []
    for path in sorted(pred_paths, key=lambda p: p.name):
        pred_sha = compute_file_sha256(path)
        adj_score = path.with_suffix(".score.json")
        adj_score_exists = adj_score.is_file()
        adj_score_sha = compute_file_sha256(adj_score) if adj_score_exists else None

        issues: list[str] = []
        pred_data: dict[str, Any] | None = None
        if not path.is_file():
            issues.append("prediction_file_missing")
        else:
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    issues.append("prediction_json_not_object")
                else:
                    pred_data = loaded
                    if loaded.get("text_only") is True:
                        issues.append("text_only_prediction")
            except Exception:
                issues.append("prediction_invalid_json")

        slice_name = infer_slice_name(path, pred_data, known_slices, wav_stem_to_slice)
        if slice_filter is not None and slice_name not in slice_filter:
            continue

        slice_info = by_name.get(slice_name) if slice_name else None
        if slice_name is None or slice_info is None:
            issues.append("unknown_slice")
        elif slice_info.get("status") != "ok":
            issues.append("manifest_slice_verification_failed")

        backend = pred_data.get("backend") if isinstance(pred_data, dict) else None
        if backend is None or not str(backend).strip():
            issues.append("missing_backend")
            backend_str = None
        else:
            backend_str = str(backend)

        audio_seconds = (
            float(pred_data["audio_seconds"])
            if isinstance(pred_data, dict) and isinstance(pred_data.get("audio_seconds"), (int, float))
            else None
        )
        manifest_audio_seconds = (
            float(slice_info["audio_seconds"])
            if slice_info is not None and isinstance(slice_info.get("audio_seconds"), (int, float))
            else None
        )
        duration_match: bool | None = None
        if audio_seconds is not None and manifest_audio_seconds is not None:
            duration_match = abs(audio_seconds - manifest_audio_seconds) <= _DURATION_TOLERANCE_SECONDS
            if not duration_match:
                issues.append("audio_duration_mismatch")

        prov = pred_data.get("provenance") if isinstance(pred_data, dict) else None
        prov_dict = prov if isinstance(prov, dict) else None
        eff_cfg = prov_dict.get("effective_config") if prov_dict and isinstance(prov_dict.get("effective_config"), dict) else None
        if eff_cfg is not None and eff_cfg.get("backend") is not None:
            eff_backend_str = str(eff_cfg["backend"]).strip()
            if backend_str is not None and eff_backend_str and eff_backend_str != backend_str:
                issues.append("backend_config_mismatch")
        recorded_audio_sha = prov_dict.get("audio_sha256") if prov_dict else None
        expected_wav_sha = slice_info.get("wav_sha256_expected") if slice_info else None

        if recorded_audio_sha is None:
            audio_hash_inference_status = "unknown_not_recorded_at_inference"
        elif expected_wav_sha is None:
            audio_hash_inference_status = "unknown_manifest_hash_missing"
        elif str(recorded_audio_sha) == str(expected_wav_sha):
            if slice_info and slice_info.get("wav_match"):
                audio_hash_inference_status = "recorded_and_current_match_manifest"
            else:
                audio_hash_inference_status = "recorded_matches_manifest_but_current_wav_unverified"
        else:
            audio_hash_inference_status = "mismatch_vs_manifest"
            issues.append("recorded_audio_sha256_mismatch")

        guard_enabled = extract_guard_enabled(pred_data) if isinstance(pred_data, dict) else False
        non_guard_config = extract_non_guard_config(pred_data) if isinstance(pred_data, dict) else None
        model_revisions = extract_model_revisions(pred_data) if isinstance(pred_data, dict) else None

        rec = {
            "batch": batch_label,
            "file": path.name,
            "path": str(path),
            "prediction_sha256": pred_sha,
            "slice_name": slice_name,
            "backend": backend_str,
            "guard_enabled": guard_enabled,
            "audio_seconds": audio_seconds,
            "manifest_audio_seconds": manifest_audio_seconds,
            "duration_match": duration_match,
            "provenance_present": prov_dict is not None,
            "recorded_audio_sha256": recorded_audio_sha,
            "manifest_wav_sha256": expected_wav_sha,
            "current_wav_sha256_verified": bool(slice_info and slice_info.get("wav_match")),
            "audio_hash_inference_status": audio_hash_inference_status,
            "git_commit": prov_dict.get("git_commit") if prov_dict else None,
            "git_dirty": prov_dict.get("git_dirty") if prov_dict else None,
            "config_sha256": prov_dict.get("config_sha256") if prov_dict else None,
            "effective_config": prov_dict.get("effective_config") if prov_dict else None,
            "non_guard_config": non_guard_config,
            "model_revisions": model_revisions,
            "runtime_versions": prov_dict.get("runtime_versions") if prov_dict else None,
            "platform": prov_dict.get("platform") if prov_dict else None,
            "device": prov_dict.get("device") if prov_dict else None,
            "benchmark_timestamp_utc": prov_dict.get("benchmark_timestamp_utc") if prov_dict else None,
            "adjacent_score_file": adj_score.name if adj_score_exists else None,
            "adjacent_score_path": str(adj_score) if adj_score_exists else None,
            "adjacent_score_sha256": adj_score_sha,
            "status": "valid" if not issues else "isolated",
            "issues": issues,
        }
        records.append(rec)

    # Duplicate sample isolation within the same batch: never silently overwrite or skip.
    key_groups: dict[tuple[str, str, bool], list[dict[str, Any]]] = {}
    for rec in records:
        if rec["slice_name"] is not None and rec["backend"] is not None:
            key = (str(rec["slice_name"]), str(rec["backend"]), bool(rec["guard_enabled"]))
            key_groups.setdefault(key, []).append(rec)

    duplicate_keys: list[dict[str, Any]] = []
    for (s_name, b_name, g_flag), group in sorted(key_groups.items()):
        if len(group) > 1:
            duplicate_keys.append(
                {
                    "batch": batch_label,
                    "slice_name": s_name,
                    "backend": b_name,
                    "guard_enabled": g_flag,
                    "files": [g["file"] for g in group],
                }
            )
            for item in group:
                if "duplicate_sample" not in item["issues"]:
                    item["issues"].append("duplicate_sample")
                item["status"] = "isolated"

    valid = [r for r in records if r["status"] == "valid"]
    isolated = [r for r in records if r["status"] != "valid"]
    return {
        "batch": batch_label,
        "total_count": len(records),
        "valid_count": len(valid),
        "isolated_count": len(isolated),
        "duplicate_groups": duplicate_keys,
        "records": records,
        "valid": valid,
        "isolated": isolated,
    }


def count_unassigned_non_event_speech(
    pred_data: dict[str, Any],
    *,
    window_start: float | None = None,
    window_end: float | None = None,
) -> dict[str, Any]:
    """Count unassigned non-event normalized characters and turns using scorer turn extraction."""
    hyp_turns = load_turns_from_benchmark_json(
        pred_data,
        window_start=window_start,
        window_end=window_end,
    )
    _, unassigned_chars = _group_normalized_text_by_speaker(hyp_turns)
    unassigned_turns = 0
    for t in hyp_turns:
        if t.get("speaker") is None:
            text = str(t.get("text", "")).strip()
            if not is_non_speech_event(text) and normalize_eval_text(text):
                unassigned_turns += 1
    raw_unassigned_words = pred_data.get("unassigned_words")
    if isinstance(raw_unassigned_words, list):
        unassigned_words_count: int | None = len(raw_unassigned_words)
    elif isinstance(raw_unassigned_words, int) and not isinstance(raw_unassigned_words, bool):
        unassigned_words_count = raw_unassigned_words
    else:
        unassigned_words_count = None
    return {
        "unassigned_non_event_turns": unassigned_turns,
        "unassigned_non_event_chars": unassigned_chars,
        "unassigned_words_count": unassigned_words_count,
    }


def run_scorer_subprocess(
    *,
    gt_path: Path,
    pred_path: Path,
    out_score_path: Path,
    collar: float = 0.25,
    window_start: float | None = None,
    window_end: float | None = None,
    repo_root: Path = REPO_ROOT,
    python_executable: str | None = None,
) -> tuple[dict[str, Any], float]:
    """Run ``scripts/score.py`` on one prediction and return ``(score_payload, elapsed_sec)``."""
    score_script = repo_root / "scripts" / "score.py"
    py_exec = python_executable or sys.executable
    cmd = [
        py_exec,
        "-B",
        str(score_script),
        str(gt_path),
        str(pred_path),
        "--collar",
        str(collar),
        "--out",
        str(out_score_path),
    ]
    if window_start is not None:
        cmd.extend(["--window-start", str(window_start)])
    if window_end is not None:
        cmd.extend(["--window-end", str(window_end)])

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"scripts/score.py failed (rc={proc.returncode}) for {pred_path.name}: {proc.stderr.strip()}"
        )
    payload = json.loads(out_score_path.read_text(encoding="utf-8"))
    return payload, round(elapsed, 6)


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_valid_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _ratio_diff(new_val: float | None, old_val: float | None) -> tuple[float | None, float | None]:
    if new_val is None or old_val is None:
        return None, None
    if not _is_finite_real(new_val) or not _is_finite_real(old_val):
        return None, None
    delta = round(float(new_val) - float(old_val), 6)
    return delta, round(delta * 100.0, 4)


def _float_equal_opt(a: Any, b: float | None, tol: float = 1e-9) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if not _is_finite_real(a) or not _is_finite_real(b):
        return False
    return abs(float(a) - float(b)) <= tol


def _incomparable_score_diff(
    new_row: dict[str, Any],
    *,
    has_existing_score: bool,
    status: str,
    reasons: list[str],
    explanation: str,
) -> dict[str, Any]:
    return {
        "has_existing_score": has_existing_score,
        "comparable": False,
        "status": status,
        "incomparable_reasons": reasons,
        "cer_old": None,
        "cer_new": new_row["cer"]["cer"],
        "cer_diff_ratio": None,
        "cer_diff_pp": None,
        "cpcer_old": None,
        "cpcer_new": new_row["cpcer"]["cpcer"],
        "cpcer_diff_ratio": None,
        "cpcer_diff_pp": None,
        "cpcer_edits_old": None,
        "cpcer_edits_new": new_row["cpcer"]["edits"],
        "cpcer_edits_diff": None,
        "cpcer_hyp_chars_old": None,
        "cpcer_hyp_chars_new": new_row["cpcer"]["hyp_chars"],
        "cpcer_hyp_chars_diff": None,
        "speaker_mapping_changed": None,
        "der_collar_old": None,
        "der_collar_new": new_row["der_collar"]["der"],
        "der_collar_diff_ratio": None,
        "der_collar_diff_pp": None,
        "der_strict_old": None,
        "der_strict_new": new_row["der_strict"]["der"],
        "der_strict_diff_ratio": None,
        "der_strict_diff_pp": None,
        "explanation": explanation,
    }


def select_comparable_adjacent_score_row(
    adj_score_path: Path | None,
    *,
    expected_gt_name: str,
    expected_pred_file: str,
    expected_backend: str,
    expected_window_start: float | None = None,
    expected_window_end: float | None = None,
    expected_collar: float = 0.25,
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    """Select the unique comparable row from an adjacent ``.score.json`` report.

    Verifies GT filename, window bounds, collar, prediction filename, and backend across all
    entries in ``results``. Returns ``(matched_row, error_status, reasons)``.
    """
    if adj_score_path is None or not adj_score_path.is_file():
        return None, "no_adjacent_score_json", []

    try:
        payload = json.loads(adj_score_path.read_text(encoding="utf-8"))
    except Exception:
        return None, "adjacent_score_unreadable", ["adjacent_score_invalid_json"]

    if not isinstance(payload, dict):
        return None, "adjacent_score_not_comparable", ["adjacent_score_not_object"]

    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return None, "adjacent_score_not_comparable", ["adjacent_score_empty_results"]

    top_reasons: list[str] = []
    gt_val = payload.get("gt")
    if not isinstance(gt_val, str) or not gt_val.strip():
        top_reasons.append("missing_gt")
    elif Path(gt_val).name != expected_gt_name:
        top_reasons.append("gt_mismatch")

    # Legacy unwindowed score JSONs may omit window_start/window_end (equivalent to None).
    adj_ws = payload.get("window_start", None)
    adj_we = payload.get("window_end", None)
    if not _float_equal_opt(adj_ws, expected_window_start):
        top_reasons.append("window_start_mismatch")
    if not _float_equal_opt(adj_we, expected_window_end):
        top_reasons.append("window_end_mismatch")

    top_collar = payload.get("collar")
    if top_collar is not None and not _float_equal_opt(top_collar, expected_collar):
        top_reasons.append("collar_mismatch")

    if top_reasons:
        return None, "adjacent_score_not_comparable", top_reasons

    matches: list[dict[str, Any]] = []
    row_diagnostics: list[str] = []
    for row in results:
        if not isinstance(row, dict):
            continue
        r_file = row.get("file")
        r_backend = row.get("backend")
        der_collar_obj = row.get("der_collar") if isinstance(row.get("der_collar"), dict) else {}
        der_strict_obj = row.get("der_strict") if isinstance(row.get("der_strict"), dict) else {}
        row_der_collar = der_collar_obj.get("collar")
        row_der_strict = der_strict_obj.get("collar")

        row_issues: list[str] = []
        if not isinstance(r_file, str) or not r_file.strip():
            row_issues.append("missing_file")
        elif Path(r_file).name != expected_pred_file:
            row_issues.append("file_mismatch")

        if not isinstance(r_backend, str) or not r_backend.strip():
            row_issues.append("missing_backend")
        elif r_backend != expected_backend:
            row_issues.append("backend_mismatch")

        if top_collar is None and row_der_collar is None:
            row_issues.append("missing_collar")
        if row_der_collar is not None and not _float_equal_opt(row_der_collar, expected_collar):
            row_issues.append("row_collar_mismatch")
        if row_der_strict is not None and not _float_equal_opt(row_der_strict, 0.0):
            row_issues.append("der_strict_collar_mismatch")

        if not row_issues:
            matches.append(row)
        else:
            for item in row_issues:
                if item not in row_diagnostics:
                    row_diagnostics.append(item)

    if len(matches) == 1:
        return matches[0], None, []
    if len(matches) > 1:
        return None, "adjacent_score_ambiguous_matches", ["multiple_matching_result_rows"]
    return None, "adjacent_score_not_comparable", row_diagnostics or ["no_matching_result_row"]


def compare_with_adjacent_score(
    new_row: dict[str, Any],
    adj_score_path: Path | None,
    *,
    expected_gt_name: str,
    expected_pred_file: str,
    expected_backend: str,
    expected_window_start: float | None = None,
    expected_window_end: float | None = None,
    expected_collar: float = 0.25,
    unassigned_non_event_chars: int = 0,
) -> dict[str, Any]:
    """Shared A-02 / A-03 adjacent score report matching and comparison helper."""
    matched_row, err_status, reasons = select_comparable_adjacent_score_row(
        adj_score_path,
        expected_gt_name=expected_gt_name,
        expected_pred_file=expected_pred_file,
        expected_backend=expected_backend,
        expected_window_start=expected_window_start,
        expected_window_end=expected_window_end,
        expected_collar=expected_collar,
    )
    if err_status == "no_adjacent_score_json":
        return compare_score_rows(new_row, None, unassigned_non_event_chars=unassigned_non_event_chars)
    if matched_row is None:
        return _incomparable_score_diff(
            new_row,
            has_existing_score=True,
            status=err_status or "adjacent_score_not_comparable",
            reasons=reasons,
            explanation=(
                f"Adjacent .score.json is not confirmed comparable ({', '.join(reasons)}); "
                "new rescored metrics preserved without computing diffs."
            ),
        )
    return compare_score_rows(new_row, matched_row, unassigned_non_event_chars=unassigned_non_event_chars)


def compare_score_rows(
    new_row: dict[str, Any],
    old_row: dict[str, Any] | None,
    *,
    unassigned_non_event_chars: int,
) -> dict[str, Any]:
    """Compare rescored metrics against an existing adjacent score report row (>=6 decimals)."""
    if old_row is None:
        return _incomparable_score_diff(
            new_row,
            has_existing_score=False,
            status="no_adjacent_score_json",
            reasons=[],
            explanation="No adjacent historical .score.json found; compare at published summary precision only.",
        )

    invalid_reasons: list[str] = []
    raw_cer_obj = old_row.get("cer")
    raw_cpcer_obj = old_row.get("cpcer")
    raw_der_c_obj = old_row.get("der_collar")
    raw_der_s_obj = old_row.get("der_strict")

    if raw_cer_obj is not None and not isinstance(raw_cer_obj, dict):
        invalid_reasons.append("invalid_old_cer_object")
    if raw_cpcer_obj is not None and not isinstance(raw_cpcer_obj, dict):
        invalid_reasons.append("invalid_old_cpcer_object")
    if raw_der_c_obj is not None and not isinstance(raw_der_c_obj, dict):
        invalid_reasons.append("invalid_old_der_collar_object")
    if raw_der_s_obj is not None and not isinstance(raw_der_s_obj, dict):
        invalid_reasons.append("invalid_old_der_strict_object")

    old_cer_obj = raw_cer_obj if isinstance(raw_cer_obj, dict) else {}
    old_cpcer_obj = raw_cpcer_obj if isinstance(raw_cpcer_obj, dict) else {}
    old_der_c_obj = raw_der_c_obj if isinstance(raw_der_c_obj, dict) else {}
    old_der_s_obj = raw_der_s_obj if isinstance(raw_der_s_obj, dict) else {}

    cer_old = old_cer_obj.get("cer")
    cpcer_old = old_cpcer_obj.get("cpcer")
    der_c_old = old_der_c_obj.get("der")
    der_s_old = old_der_s_obj.get("der")
    edits_old = old_cpcer_obj.get("edits")
    hyp_old = old_cpcer_obj.get("hyp_chars")
    old_map = old_cpcer_obj.get("speaker_mapping")

    if cer_old is not None and not _is_finite_real(cer_old):
        invalid_reasons.append("invalid_old_cer")
    if cpcer_old is not None and not _is_finite_real(cpcer_old):
        invalid_reasons.append("invalid_old_cpcer")
    if der_c_old is not None and not _is_finite_real(der_c_old):
        invalid_reasons.append("invalid_old_der_collar")
    if der_s_old is not None and not _is_finite_real(der_s_old):
        invalid_reasons.append("invalid_old_der_strict")
    if edits_old is not None and not _is_valid_int(edits_old):
        invalid_reasons.append("invalid_old_cpcer_edits")
    if hyp_old is not None and not _is_valid_int(hyp_old):
        invalid_reasons.append("invalid_old_cpcer_hyp_chars")
    if old_map is not None and not isinstance(old_map, dict):
        invalid_reasons.append("invalid_old_speaker_mapping")

    if invalid_reasons:
        return _incomparable_score_diff(
            new_row,
            has_existing_score=True,
            status="adjacent_score_invalid_values",
            reasons=invalid_reasons,
            explanation=(
                f"Adjacent .score.json contains non-numeric or non-finite values ({', '.join(invalid_reasons)}); "
                "new rescored metrics preserved without computing diffs."
            ),
        )

    cer_d, cer_pp = _ratio_diff(new_row["cer"]["cer"], cer_old)
    cpcer_d, cpcer_pp = _ratio_diff(new_row["cpcer"]["cpcer"], cpcer_old)
    der_c_d, der_c_pp = _ratio_diff(new_row["der_collar"]["der"], der_c_old)
    der_s_d, der_s_pp = _ratio_diff(new_row["der_strict"]["der"], der_s_old)

    edits_new = new_row["cpcer"].get("edits")
    edits_diff = (int(edits_new) - int(edits_old)) if edits_old is not None and edits_new is not None else None

    hyp_new = new_row["cpcer"].get("hyp_chars")
    hyp_diff = (int(hyp_new) - int(hyp_old)) if hyp_old is not None and hyp_new is not None else None

    new_map = new_row["cpcer"].get("speaker_mapping")
    mapping_changed: bool | None = (old_map != new_map) if old_map is not None else None

    missing_historical_fields: list[str] = []
    if cer_old is None:
        missing_historical_fields.append("cer")
    if cpcer_old is None:
        missing_historical_fields.append("cpcer")
    if der_c_old is None:
        missing_historical_fields.append("der_collar")
    if der_s_old is None:
        missing_historical_fields.append("der_strict")
    if edits_old is None:
        missing_historical_fields.append("cpcer.edits")
    if hyp_old is None:
        missing_historical_fields.append("cpcer.hyp_chars")
    if old_map is None:
        missing_historical_fields.append("cpcer.speaker_mapping")

    der_s_zero_or_missing = der_s_d == 0.0 or der_s_old is None
    all_zero = (
        cer_d == 0.0
        and cpcer_d == 0.0
        and der_c_d == 0.0
        and der_s_zero_or_missing
        and (edits_diff == 0 or edits_old is None)
        and (hyp_diff == 0 or hyp_old is None)
        and (mapping_changed is False or mapping_changed is None)
    )
    if all_zero and not missing_historical_fields:
        status = "exact_match"
        explanation = "All rescored metrics, edit counts, and speaker mappings exactly match adjacent .score.json."
    elif all_zero and missing_historical_fields:
        status = "exact_match_with_historical_missing_fields"
        explanation = (
            "All available historical metrics match rescored values; legacy score JSON omitted: "
            f"{', '.join(missing_historical_fields)}."
        )
    elif (
        cer_d == 0.0
        and der_c_d == 0.0
        and der_s_zero_or_missing
        and edits_diff == unassigned_non_event_chars
        and hyp_diff == unassigned_non_event_chars
        and unassigned_non_event_chars > 0
        and mapping_changed is False
    ):
        status = "cpcer_unassigned_char_insertion_penalty"
        explanation = (
            f"cpCER delta is explained 100% by {unassigned_non_event_chars} unassigned non-event "
            f"normalized char(s) now penalized as insertions (+{edits_diff} edits, +{hyp_diff} hyp_chars; "
            "speaker mapping unchanged, CER and DER identical)."
        )
    elif (
        cer_d == 0.0
        and der_c_d == 0.0
        and der_s_zero_or_missing
        and unassigned_non_event_chars > 0
        and mapping_changed is True
    ):
        status = "cpcer_unassigned_chars_and_mapping_changed"
        explanation = (
            f"cpCER changed with {unassigned_non_event_chars} unassigned non-event char(s) "
            f"(edits diff={edits_diff}, hyp_chars diff={hyp_diff}) and speaker_mapping changed."
        )
    else:
        status = "metric_difference_requires_inspection"
        explanation = (
            f"Metric delta detected: cer_diff={cer_d}, cpcer_diff={cpcer_d}, "
            f"edits_diff={edits_diff}, hyp_chars_diff={hyp_diff}, "
            f"unassigned_chars={unassigned_non_event_chars}, mapping_changed={mapping_changed}."
        )

    return {
        "has_existing_score": True,
        "comparable": True,
        "status": status,
        "incomparable_reasons": [],
        "missing_historical_fields": missing_historical_fields,
        "cer_old": cer_old,
        "cer_new": new_row["cer"]["cer"],
        "cer_diff_ratio": cer_d,
        "cer_diff_pp": cer_pp,
        "cpcer_old": cpcer_old,
        "cpcer_new": new_row["cpcer"]["cpcer"],
        "cpcer_diff_ratio": cpcer_d,
        "cpcer_diff_pp": cpcer_pp,
        "cpcer_edits_old": edits_old,
        "cpcer_edits_new": edits_new,
        "cpcer_edits_diff": edits_diff,
        "cpcer_hyp_chars_old": hyp_old,
        "cpcer_hyp_chars_new": hyp_new,
        "cpcer_hyp_chars_diff": hyp_diff,
        "speaker_mapping_changed": mapping_changed,
        "old_speaker_mapping": old_map,
        "new_speaker_mapping": new_map,
        "der_collar_old": der_c_old,
        "der_collar_new": new_row["der_collar"]["der"],
        "der_collar_diff_ratio": der_c_d,
        "der_collar_diff_pp": der_c_pp,
        "der_strict_old": der_s_old,
        "der_strict_new": new_row["der_strict"]["der"],
        "der_strict_diff_ratio": der_s_d,
        "der_strict_diff_pp": der_s_pp,
        "explanation": explanation,
    }


def _bytes_to_gib(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return round(float(val) / (1024.0**3), 4)
    return None


def _opt_float(val: Any, digits: int = 4) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return round(float(val), digits)
    return None


def extract_historical_runtime(pred_data: dict[str, Any]) -> dict[str, Any]:
    """Extract historical inference timing & memory fields without fabricating missing values."""
    return {
        "audio_seconds": _opt_float(pred_data.get("audio_seconds"), 3),
        "setup_seconds": _opt_float(pred_data.get("setup_seconds"), 4),
        "processing_seconds": _opt_float(pred_data.get("processing_seconds"), 4),
        "asr_seconds": _opt_float(pred_data.get("asr_seconds"), 4),
        "diarization_seconds": _opt_float(pred_data.get("diarization_seconds"), 4),
        "alignment_seconds": _opt_float(pred_data.get("alignment_seconds"), 4),
        "rtf": _opt_float(pred_data.get("rtf"), 6),
        "peak_process_rss_bytes": pred_data.get("peak_process_rss_bytes")
        if isinstance(pred_data.get("peak_process_rss_bytes"), int)
        and not isinstance(pred_data.get("peak_process_rss_bytes"), bool)
        else None,
        "peak_process_rss_gib": _bytes_to_gib(pred_data.get("peak_process_rss_bytes")),
        "peak_mlx_bytes": pred_data.get("peak_mlx_bytes")
        if isinstance(pred_data.get("peak_mlx_bytes"), int)
        and not isinstance(pred_data.get("peak_mlx_bytes"), bool)
        else None,
        "peak_mlx_gib": _bytes_to_gib(pred_data.get("peak_mlx_bytes")),
    }


def rescore_baseline_batch(
    inventory: dict[str, Any],
    manifest_verification: dict[str, Any],
    data_root: Path,
    out_scores_dir: Path,
    *,
    collar: float = 0.25,
    repo_root: Path = REPO_ROOT,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Rescore all valid inventoried predictions via ``scripts/score.py`` and compare against existing scores."""
    validate_rescore_output_plan(inventory, out_scores_dir)

    out_scores_dir.mkdir(parents=True, exist_ok=True)
    scorer_id = get_scorer_identity(repo_root, collar=collar)
    by_name = manifest_verification["by_name"]

    rows: list[dict[str, Any]] = []
    total_rescore_elapsed = 0.0

    for rec in inventory["valid"]:
        slice_name = str(rec["slice_name"])
        slice_info = by_name[slice_name]
        gt_path = data_root / str(slice_info["gt_relpath"])
        pred_path = Path(rec["path"])
        out_score_path = out_scores_dir / f"{pred_path.stem}.score.json"

        score_payload, elapsed = run_scorer_subprocess(
            gt_path=gt_path,
            pred_path=pred_path,
            out_score_path=out_score_path,
            collar=collar,
            repo_root=repo_root,
            python_executable=python_executable,
        )
        total_rescore_elapsed += elapsed
        new_row = score_payload["results"][0]

        pred_data = json.loads(pred_path.read_text(encoding="utf-8"))
        unassigned = count_unassigned_non_event_speech(pred_data)

        adj_path = Path(rec["adjacent_score_path"]) if rec.get("adjacent_score_path") else None
        diff_info = compare_with_adjacent_score(
            new_row,
            adj_path,
            expected_gt_name=gt_path.name,
            expected_pred_file=pred_path.name,
            expected_backend=str(rec["backend"]),
            expected_window_start=None,
            expected_window_end=None,
            expected_collar=collar,
            unassigned_non_event_chars=unassigned["unassigned_non_event_chars"],
        )

        # scripts/score.py scores _turns_to_full_text(hyp_turns) (final transcript text),
        # not a separate pure-ASR-only text pass.
        text_source_label = "最終稿文字"
        rows.append(
            {
                "slice_name": slice_name,
                "synthetic_concat": bool(slice_info.get("synthetic_concat")),
                "file": rec["file"],
                "backend": rec["backend"],
                "prediction_sha256": rec["prediction_sha256"],
                "gt_sha256": slice_info["gt_sha256_actual"],
                "new_score_file": out_score_path.name,
                "new_score_sha256": compute_file_sha256(out_score_path),
                "rescore_elapsed_seconds": elapsed,
                "text_source_label": text_source_label,
                "text_metrics": {
                    "cer": new_row["cer"]["cer"],
                    "edits": new_row["cer"]["edits"],
                    "substitutions": new_row["cer"]["substitutions"],
                    "deletions": new_row["cer"]["deletions"],
                    "insertions": new_row["cer"]["insertions"],
                    "ref_chars": new_row["cer"]["ref_chars"],
                    "hyp_chars": new_row["cer"]["hyp_chars"],
                    "asr_non_punct_chars": pred_data.get("asr_non_punct_chars"),
                    "aligned_non_punct_chars": pred_data.get("aligned_non_punct_chars"),
                },
                "full_metrics": {
                    "cpcer": new_row["cpcer"]["cpcer"],
                    "cpcer_edits": new_row["cpcer"]["edits"],
                    "cpcer_ref_chars": new_row["cpcer"]["ref_chars"],
                    "cpcer_hyp_chars": new_row["cpcer"]["hyp_chars"],
                    "ref_speakers": new_row["ref_speakers"],
                    "hyp_speakers": new_row["hyp_speakers"],
                    "der_collar": new_row["der_collar"]["der"],
                    "der_strict": new_row["der_strict"]["der"],
                    "missed_rate": new_row["der_collar"]["missed_rate"],
                    "false_alarm_rate": new_row["der_collar"]["false_alarm_rate"],
                    "confusion_rate": new_row["der_collar"]["confusion_rate"],
                    "missed_speech_sec": new_row["der_collar"]["missed_speech_sec"],
                    "false_alarm_sec": new_row["der_collar"]["false_alarm_sec"],
                    "speaker_confusion_sec": new_row["der_collar"]["speaker_confusion_sec"],
                    "total_ref_speech_sec": new_row["der_collar"]["total_ref_speech_sec"],
                    "unassigned_non_event_turns": unassigned["unassigned_non_event_turns"],
                    "unassigned_non_event_chars": unassigned["unassigned_non_event_chars"],
                    "unassigned_words_count": unassigned["unassigned_words_count"],
                },
                "diff_vs_existing_score": diff_info,
                "historical_runtime": extract_historical_runtime(pred_data),
            }
        )

    return {
        "execution_mode": "rescore_only",
        "scorer": scorer_id,
        "scored_count": len(rows),
        "isolated_count": inventory["isolated_count"],
        "isolated": inventory["isolated"],
        "total_rescore_elapsed_seconds": round(total_rescore_elapsed, 6),
        "rows": rows,
    }


def _extract_guard_telemetry(pred_data: dict[str, Any]) -> dict[str, Any] | None:
    cg = pred_data.get("cohere_guard")
    if not isinstance(cg, dict):
        return None
    counts = cg.get("counts") if isinstance(cg.get("counts"), dict) else {}
    seconds = cg.get("seconds") if isinstance(cg.get("seconds"), dict) else {}
    windows_raw = cg.get("windows") if isinstance(cg.get("windows"), list) else []
    windows_safe = []
    for w in windows_raw:
        if not isinstance(w, dict):
            continue
        windows_safe.append(
            {
                "index": w.get("index"),
                "start": w.get("start"),
                "end": w.get("end"),
                "duration": w.get("duration"),
                "split_at": w.get("split_at"),
                "status": w.get("status"),
                "review_required": w.get("review_required"),
                "strong": w.get("strong"),
                "auxiliary": w.get("auxiliary"),
                "failures": w.get("failures"),
                "rerun_seconds": w.get("rerun_seconds"),
            }
        )
    return {
        "enabled": cg.get("enabled"),
        "token_telemetry": cg.get("token_telemetry"),
        "candidates": counts.get("candidates"),
        "triggered": counts.get("triggered"),
        "rerun": counts.get("rerun"),
        "adopted": counts.get("adopted"),
        "reverted": counts.get("reverted"),
        "budget_skipped": counts.get("budget_skipped"),
        "needs_review": counts.get("needs_review"),
        "rerun_adopted_seconds": seconds.get("rerun_adopted"),
        "rerun_discarded_seconds": seconds.get("rerun_discarded"),
        "rerun_total_seconds": seconds.get("rerun_total"),
        "guard_overhead_seconds": seconds.get("guard_overhead"),
        "guard_total_seconds": seconds.get("guard_total"),
        "windows": windows_safe,
    }


def _summarize_guard_count_metric(
    batch_pairs: list[dict[str, Any]],
    field: str,
) -> tuple[int | None, dict[str, Any]]:
    """Aggregate a Guard telemetry integer count without fabricating 0 for missing telemetry."""
    total_pairs = len(batch_pairs)
    vals = [
        int(p["guard_telemetry"][field])
        for p in batch_pairs
        if p["guard_telemetry"]
        and isinstance(p["guard_telemetry"].get(field), int)
        and not isinstance(p["guard_telemetry"].get(field), bool)
    ]
    observed_pairs = len(vals)
    complete = total_pairs > 0 and observed_pairs == total_pairs
    observed_sum = sum(vals) if observed_pairs > 0 else None
    full_total = observed_sum if complete else None
    return full_total, {
        "observed_pairs": observed_pairs,
        "total_pairs": total_pairs,
        "observed_sum": observed_sum,
        "complete": complete,
    }


def validate_guard_output_plan(
    off_inventory: dict[str, Any],
    on_batches: list[tuple[str, dict[str, Any], bool]],
    out_scores_dir: Path,
) -> None:
    """Validate all OFF/ON/confirmation batch labels and score destinations up front (case-insensitive + no overwrites)."""
    off_label = validate_safe_filename_component(str(off_inventory.get("batch", "")), kind="OFF batch label")
    seen_labels_cf: dict[str, str] = {off_label.casefold(): off_label}
    seen_destinations: dict[tuple[Path, str], tuple[str, str]] = {}
    existing_cf = _existing_dir_names_casefold(out_scores_dir)

    for rec in off_inventory.get("valid", []):
        rec_tag = validate_safe_filename_component(str(rec.get("batch", off_label)), kind="OFF record batch label")
        pred_path = Path(rec["path"])
        _validate_score_destination(
            out_scores_dir,
            f"{rec_tag}__{pred_path.stem}.score.json",
            seen_destinations=seen_destinations,
            source_key=(rec_tag, str(rec["file"])),
            existing_names_cf=existing_cf,
        )

    for batch_label, on_inv, _ in on_batches:
        safe_label = validate_safe_filename_component(str(batch_label), kind="ON/confirmation batch label")
        cf = safe_label.casefold()
        if cf in seen_labels_cf:
            raise ValueError(
                f"Case-insensitive duplicate Guard batch label across OFF/ON/confirmation batches: "
                f"{safe_label!r} collides with {seen_labels_cf[cf]!r}"
            )
        seen_labels_cf[cf] = safe_label
        for rec in on_inv.get("valid", []):
            pred_path = Path(rec["path"])
            _validate_score_destination(
                out_scores_dir,
                f"{safe_label}__{pred_path.stem}.score.json",
                seen_destinations=seen_destinations,
                source_key=(safe_label, str(rec["file"])),
                existing_names_cf=existing_cf,
            )


def evaluate_guard_batches(
    *,
    off_inventory: dict[str, Any],
    on_batches: list[tuple[str, dict[str, Any], bool]],
    manifest_verification: dict[str, Any],
    data_root: Path,
    out_scores_dir: Path,
    collar: float = 0.25,
    repo_root: Path = REPO_ROOT,
    python_executable: str | None = None,
    seed_score_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pair Guard OFF and ON batches by slice/backend/verifiable non-guard config with hash reuse.

    Parameters
    ----------
    on_batches:
        List of ``(batch_label, inventory_dict, is_confirmation_rerun)``.
        Confirmation reruns are explicitly marked ``counts_as_new_independent_sample = False``
        and never increase ``unique_independent_pairs``.
    """
    # Validate all batch labels and score output paths before creating dirs or writing any file.
    validate_guard_output_plan(off_inventory, on_batches, out_scores_dir)

    out_scores_dir.mkdir(parents=True, exist_ok=True)
    scorer_id = get_scorer_identity(repo_root, collar=collar)
    by_name = manifest_verification["by_name"]

    # In-run deterministic score deduplication map keyed by exact (pred_sha, gt_sha, window, collar, scorer).
    score_cache: dict[str, dict[str, Any]] = dict(seed_score_cache) if seed_score_cache else {}
    reuse_events: list[dict[str, Any]] = []
    total_rescore_elapsed = 0.0

    def _score_record(rec: dict[str, Any], tag: str) -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal total_rescore_elapsed
        slice_info = by_name[str(rec["slice_name"])]
        gt_path = data_root / str(slice_info["gt_relpath"])
        gt_sha = str(slice_info["gt_sha256_actual"])
        pred_sha = str(rec["prediction_sha256"])
        key = make_score_reuse_key(
            prediction_sha256=pred_sha,
            gt_sha256=gt_sha,
            window_start=None,
            window_end=None,
            collar=collar,
            scorer_fingerprint=scorer_id["scorer_fingerprint"],
        )
        if key in score_cache:
            cached = score_cache[key]
            reuse_info = {
                "reused": True,
                "reuse_key_sha256": key,
                "canonical_score_file": cached["score_file"],
                "canonical_source_batch": cached["source_batch"],
                "canonical_source_file": cached["source_file"],
                "consumer_batch": rec["batch"],
                "consumer_file": rec["file"],
            }
            reuse_events.append(reuse_info)
            return cached["row"], reuse_info

        pred_path = Path(rec["path"])
        out_score_path = out_scores_dir / f"{tag}__{pred_path.stem}.score.json"
        payload, elapsed = run_scorer_subprocess(
            gt_path=gt_path,
            pred_path=pred_path,
            out_score_path=out_score_path,
            collar=collar,
            repo_root=repo_root,
            python_executable=python_executable,
        )
        total_rescore_elapsed += elapsed
        row = payload["results"][0]
        score_cache[key] = {
            "row": row,
            "score_file": out_score_path.name,
            "source_batch": rec["batch"],
            "source_file": rec["file"],
            "elapsed_seconds": elapsed,
        }
        return row, {
            "reused": False,
            "reuse_key_sha256": key,
            "canonical_score_file": out_score_path.name,
            "canonical_source_batch": rec["batch"],
            "canonical_source_file": rec["file"],
            "elapsed_seconds": elapsed,
        }

    off_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    off_non_off_isolated: list[dict[str, Any]] = []
    for rec in off_inventory["valid"]:
        if rec["guard_enabled"]:
            off_non_off_isolated.append(
                {"file": rec["file"], "batch": rec["batch"], "reason": "guard_enabled_in_off_batch"}
            )
            continue
        off_by_key[(str(rec["slice_name"]), str(rec["backend"]))] = rec

    def _pair_mismatch_reasons(off_rec: dict[str, Any], on_rec: dict[str, Any]) -> list[str]:
        reasons: list[str] = []
        if off_rec["non_guard_config"] is None or on_rec["non_guard_config"] is None:
            reasons.append("missing_verifiable_non_guard_config")
        elif off_rec["non_guard_config"] != on_rec["non_guard_config"]:
            reasons.append("non_guard_config_mismatch")

        if off_rec["model_revisions"] is None or on_rec["model_revisions"] is None:
            reasons.append("missing_verifiable_model_revisions")
        elif off_rec["model_revisions"] != on_rec["model_revisions"]:
            reasons.append("model_revisions_mismatch")

        if off_rec["recorded_audio_sha256"] is None or on_rec["recorded_audio_sha256"] is None:
            reasons.append("missing_recorded_audio_sha256")
        elif off_rec["recorded_audio_sha256"] != on_rec["recorded_audio_sha256"]:
            reasons.append("audio_sha256_mismatch")
        return reasons

    # Pre-scan primary batches so unique_independent_pairs reflects ONLY valid primary pairs,
    # independent of batch list order.
    primary_valid_keys: set[tuple[str, str]] = set()
    primary_isolated_keys: set[tuple[str, str]] = set()
    for _, on_inv, is_confirmation in on_batches:
        if is_confirmation:
            continue
        for on_rec in on_inv["valid"]:
            key = (str(on_rec["slice_name"]), str(on_rec["backend"]))
            if not on_rec["guard_enabled"]:
                primary_isolated_keys.add(key)
                continue
            off_rec = off_by_key.get(key)
            if off_rec is None:
                continue
            if _pair_mismatch_reasons(off_rec, on_rec):
                primary_isolated_keys.add(key)
            else:
                primary_valid_keys.add(key)

    batch_summaries: list[dict[str, Any]] = []
    all_pairs: list[dict[str, Any]] = []
    matched_off_keys: set[tuple[str, str]] = set()
    isolated_pairs: list[dict[str, Any]] = list(off_non_off_isolated)
    orphan_confirmation_count = 0

    for batch_label, on_inv, is_confirmation in on_batches:
        batch_pairs: list[dict[str, Any]] = []
        batch_unpaired_on: list[dict[str, Any]] = []
        batch_isolated: list[dict[str, Any]] = list(on_inv["isolated"])
        batch_orphan_confirmations = 0

        for on_rec in on_inv["valid"]:
            key = (str(on_rec["slice_name"]), str(on_rec["backend"]))
            if not on_rec["guard_enabled"]:
                item = {
                    "batch": batch_label,
                    "slice_name": key[0],
                    "backend": key[1],
                    "file": on_rec["file"],
                    "reason": "guard_not_enabled_in_on_batch",
                }
                batch_isolated.append(item)
                isolated_pairs.append(item)
                continue

            off_rec = off_by_key.get(key)
            if off_rec is None:
                batch_unpaired_on.append(
                    {
                        "batch": batch_label,
                        "slice_name": key[0],
                        "backend": key[1],
                        "file": on_rec["file"],
                        "reason": "no_matching_off_prediction",
                    }
                )
                continue

            mismatch_reasons = _pair_mismatch_reasons(off_rec, on_rec)
            if mismatch_reasons:
                item = {
                    "batch": batch_label,
                    "slice_name": key[0],
                    "backend": key[1],
                    "off_file": off_rec["file"],
                    "on_file": on_rec["file"],
                    "reasons": mismatch_reasons,
                }
                batch_isolated.append(item)
                isolated_pairs.append(item)
                continue

            # Confirmation reruns MUST correspond to a valid primary pair; orphan confirmations
            # never inflate unique_independent_pairs and are isolated with an explicit reason.
            if is_confirmation and key not in primary_valid_keys:
                orphan_reasons = ["missing_valid_primary_pair"]
                if key in primary_isolated_keys:
                    orphan_reasons.append("primary_pair_isolated")
                item = {
                    "batch": batch_label,
                    "slice_name": key[0],
                    "backend": key[1],
                    "off_file": off_rec["file"],
                    "on_file": on_rec["file"],
                    "reasons": orphan_reasons,
                }
                batch_isolated.append(item)
                isolated_pairs.append(item)
                batch_orphan_confirmations += 1
                orphan_confirmation_count += 1
                continue

            matched_off_keys.add(key)

            off_score, off_reuse = _score_record(off_rec, off_rec["batch"])
            on_score, on_reuse = _score_record(on_rec, batch_label)

            off_data = json.loads(Path(off_rec["path"]).read_text(encoding="utf-8"))
            on_data = json.loads(Path(on_rec["path"]).read_text(encoding="utf-8"))
            off_rt = extract_historical_runtime(off_data)
            on_rt = extract_historical_runtime(on_data)
            guard_tel = _extract_guard_telemetry(on_data)
            off_unassigned = count_unassigned_non_event_speech(off_data)
            on_unassigned = count_unassigned_non_event_speech(on_data)

            # Shared R1-01 adjacent score report matching & comparability check for ON.
            on_adj_path = Path(on_rec["adjacent_score_path"]) if on_rec.get("adjacent_score_path") else None
            gt_name = Path(str(by_name[key[0]]["gt_relpath"])).name
            on_adj_diff = (
                compare_with_adjacent_score(
                    on_score,
                    on_adj_path,
                    expected_gt_name=gt_name,
                    expected_pred_file=on_rec["file"],
                    expected_backend=key[1],
                    expected_window_start=None,
                    expected_window_end=None,
                    expected_collar=collar,
                    unassigned_non_event_chars=on_unassigned["unassigned_non_event_chars"],
                )
                if on_adj_path is not None
                else None
            )

            cer_d, cer_pp = _ratio_diff(on_score["cer"]["cer"], off_score["cer"]["cer"])
            cpcer_d, cpcer_pp = _ratio_diff(on_score["cpcer"]["cpcer"], off_score["cpcer"]["cpcer"])
            der_c_d, der_c_pp = _ratio_diff(on_score["der_collar"]["der"], off_score["der_collar"]["der"])
            der_s_d, der_s_pp = _ratio_diff(on_score["der_strict"]["der"], off_score["der_strict"]["der"])

            pair_entry = {
                "batch": batch_label,
                "is_confirmation_rerun": bool(is_confirmation),
                "counts_as_new_independent_sample": not bool(is_confirmation),
                "independent_sample_key": f"{key[0]}::{key[1]}",
                "slice_name": key[0],
                "synthetic_concat": bool(by_name[key[0]].get("synthetic_concat")),
                "backend": key[1],
                "off_source": {
                    "batch": off_rec["batch"],
                    "file": off_rec["file"],
                    "prediction_sha256": off_rec["prediction_sha256"],
                    "git_commit": off_rec["git_commit"],
                    "git_dirty": off_rec["git_dirty"],
                    "benchmark_timestamp_utc": off_rec["benchmark_timestamp_utc"],
                    "score_reuse": off_reuse,
                },
                "on_source": {
                    "batch": batch_label,
                    "file": on_rec["file"],
                    "prediction_sha256": on_rec["prediction_sha256"],
                    "git_commit": on_rec["git_commit"],
                    "git_dirty": on_rec["git_dirty"],
                    "benchmark_timestamp_utc": on_rec["benchmark_timestamp_utc"],
                    "score_reuse": on_reuse,
                },
                "off_metrics": {
                    "cer": off_score["cer"]["cer"],
                    "substitutions": off_score["cer"]["substitutions"],
                    "deletions": off_score["cer"]["deletions"],
                    "insertions": off_score["cer"]["insertions"],
                    "edits": off_score["cer"]["edits"],
                    "ref_chars": off_score["cer"]["ref_chars"],
                    "cpcer": off_score["cpcer"]["cpcer"],
                    "der_collar": off_score["der_collar"]["der"],
                    "der_strict": off_score["der_strict"]["der"],
                    "unassigned_non_event_chars": off_unassigned["unassigned_non_event_chars"],
                    "processing_seconds": off_rt["processing_seconds"],
                    "setup_seconds": off_rt["setup_seconds"],
                    "rtf": off_rt["rtf"],
                    "peak_process_rss_gib": off_rt["peak_process_rss_gib"],
                    "peak_mlx_gib": off_rt["peak_mlx_gib"],
                },
                "on_metrics": {
                    "cer": on_score["cer"]["cer"],
                    "substitutions": on_score["cer"]["substitutions"],
                    "deletions": on_score["cer"]["deletions"],
                    "insertions": on_score["cer"]["insertions"],
                    "edits": on_score["cer"]["edits"],
                    "ref_chars": on_score["cer"]["ref_chars"],
                    "cpcer": on_score["cpcer"]["cpcer"],
                    "der_collar": on_score["der_collar"]["der"],
                    "der_strict": on_score["der_strict"]["der"],
                    "unassigned_non_event_chars": on_unassigned["unassigned_non_event_chars"],
                    "processing_seconds": on_rt["processing_seconds"],
                    "setup_seconds": on_rt["setup_seconds"],
                    "rtf": on_rt["rtf"],
                    "peak_process_rss_gib": on_rt["peak_process_rss_gib"],
                    "peak_mlx_gib": on_rt["peak_mlx_gib"],
                },
                "delta_on_minus_off": {
                    "cer_ratio": cer_d,
                    "cer_pp": cer_pp,
                    "cpcer_ratio": cpcer_d,
                    "cpcer_pp": cpcer_pp,
                    "der_collar_ratio": der_c_d,
                    "der_collar_pp": der_c_pp,
                    "der_strict_ratio": der_s_d,
                    "der_strict_pp": der_s_pp,
                    "substitutions": on_score["cer"]["substitutions"] - off_score["cer"]["substitutions"],
                    "deletions": on_score["cer"]["deletions"] - off_score["cer"]["deletions"],
                    "insertions": on_score["cer"]["insertions"] - off_score["cer"]["insertions"],
                    "edits": on_score["cer"]["edits"] - off_score["cer"]["edits"],
                },
                "guard_telemetry": guard_tel,
                "on_vs_adjacent_score_diff": on_adj_diff,
            }
            batch_pairs.append(pair_entry)
            all_pairs.append(pair_entry)

        # Compute batch cost totals without fabricating missing fields.
        rerun_vals = [
            p["guard_telemetry"]["rerun_total_seconds"]
            for p in batch_pairs
            if p["guard_telemetry"] and isinstance(p["guard_telemetry"].get("rerun_total_seconds"), (int, float))
        ]
        overhead_vals = [
            p["guard_telemetry"]["guard_overhead_seconds"]
            for p in batch_pairs
            if p["guard_telemetry"] and isinstance(p["guard_telemetry"].get("guard_overhead_seconds"), (int, float))
        ]
        guard_total_vals = [
            p["guard_telemetry"]["guard_total_seconds"]
            for p in batch_pairs
            if p["guard_telemetry"] and isinstance(p["guard_telemetry"].get("guard_total_seconds"), (int, float))
        ]
        off_proc_vals = [
            p["off_metrics"]["processing_seconds"]
            for p in batch_pairs
            if isinstance(p["off_metrics"].get("processing_seconds"), (int, float))
        ]

        rerun_sum = round(sum(rerun_vals), 4) if len(rerun_vals) == len(batch_pairs) and batch_pairs else None
        overhead_sum = round(sum(overhead_vals), 4) if len(overhead_vals) == len(batch_pairs) and batch_pairs else None
        guard_total_sum = (
            round(sum(guard_total_vals), 4)
            if len(guard_total_vals) == len(batch_pairs) and batch_pairs
            else None
        )
        off_proc_sum = (
            round(sum(off_proc_vals), 4) if len(off_proc_vals) == len(batch_pairs) and batch_pairs else None
        )
        cost_ratio = (
            round(guard_total_sum / off_proc_sum, 6)
            if guard_total_sum is not None and off_proc_sum is not None and off_proc_sum > 0
            else None
        )

        triggered_total, trig_meta = _summarize_guard_count_metric(batch_pairs, "triggered")
        adopted_total, adpt_meta = _summarize_guard_count_metric(batch_pairs, "adopted")
        reverted_total, rev_meta = _summarize_guard_count_metric(batch_pairs, "reverted")

        batch_summaries.append(
            {
                "batch": batch_label,
                "is_confirmation_rerun": bool(is_confirmation),
                "counts_as_new_independent_sample": not bool(is_confirmation),
                "paired_count": len(batch_pairs),
                "unpaired_on_count": len(batch_unpaired_on),
                "isolated_count": len(batch_isolated),
                "orphan_confirmation_count": batch_orphan_confirmations,
                "triggered_windows_total": triggered_total,
                "adopted_windows_total": adopted_total,
                "reverted_windows_total": reverted_total,
                "telemetry_summary": {
                    "total_pairs": len(batch_pairs),
                    "triggered": trig_meta,
                    "adopted": adpt_meta,
                    "reverted": rev_meta,
                },
                "rerun_total_seconds": rerun_sum,
                "guard_overhead_seconds": overhead_sum,
                "guard_total_seconds": guard_total_sum,
                "matched_off_processing_seconds": off_proc_sum,
                "guard_cost_ratio_of_off_processing": cost_ratio,
                "pairs": batch_pairs,
                "unpaired_on": batch_unpaired_on,
                "isolated": batch_isolated,
            }
        )

    unpaired_off = [
        {
            "batch": rec["batch"],
            "slice_name": key[0],
            "backend": key[1],
            "file": rec["file"],
            "reason": "no_matching_on_prediction",
        }
        for key, rec in sorted(off_by_key.items())
        if key not in matched_off_keys
    ]

    return {
        "execution_mode": "rescore_only",
        "scorer": scorer_id,
        "unique_independent_pairs": len(primary_valid_keys),
        "total_paired_evaluations": len(all_pairs),
        "confirmation_rerun_evaluations": sum(1 for p in all_pairs if p["is_confirmation_rerun"]),
        "orphan_confirmation_count": orphan_confirmation_count,
        "non_independence_note": (
            "Unique independent pairs count valid primary-batch (slice, backend) pairs only. "
            "Confirmation reruns reuse the same audio slices and models and do not increase "
            "independent sample count."
        ),
        "total_rescore_elapsed_seconds": round(total_rescore_elapsed, 6),
        "unique_scores_computed": len(score_cache),
        "score_reuse_hits": len(reuse_events),
        "score_reuse_map": reuse_events,
        "unpaired_off": unpaired_off,
        "isolated_pairs": isolated_pairs,
        "batches": batch_summaries,
    }


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching ``[start, end]`` intervals (ignoring non-positive durations)."""
    cleaned = sorted((max(0.0, float(s)), max(0.0, float(e))) for s, e in intervals if float(e) > float(s))
    if not cleaned:
        return []
    merged: list[tuple[float, float]] = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def interval_total_seconds(intervals: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in intervals)


def interval_overlap_seconds(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
) -> float:
    """Exact continuous-time overlap between two sorted disjoint interval lists."""
    i = 0
    j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _extract_speaker_intervals(items: list[dict[str, Any]]) -> dict[str, list[tuple[float, float]]]:
    """Group valid speaker intervals and merge each speaker's own overlapping intervals."""
    raw_by_spk: dict[str, list[tuple[float, float]]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        spk = item.get("speaker")
        if spk is None:
            continue
        txt = str(item.get("text", ""))
        if txt.strip() and is_non_speech_event(txt):
            continue
        if item.get("start") is None or item.get("end") is None:
            continue
        start = max(0.0, float(item["start"]))
        end = max(0.0, float(item["end"]))
        if end > start:
            raw_by_spk.setdefault(str(spk), []).append((start, end))
    return {spk: merge_intervals(iv) for spk, iv in sorted(raw_by_spk.items())}


def _bucket_name_for_duration(seconds: float) -> str:
    if seconds <= 1.0:
        return "<=1s"
    if seconds <= 5.0:
        return ">1-5s"
    return ">5s"


def _evaluate_stage_against_ref(
    ref_by_spk: dict[str, list[tuple[float, float]]],
    hyp_items: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Evaluate one prediction stage independently via whole-clip 1-to-1 maximum-time-overlap matching."""
    if hyp_items is None:
        return {
            "available": False,
            "hyp_speaker_count": None,
            "speaker_mapping": None,
            "buckets": None,
            "per_ref_speaker": None,
            "overlap_counts": None,
        }

    hyp_by_spk = _extract_speaker_intervals(hyp_items)
    ref_spks = sorted(ref_by_spk.keys())
    hyp_spks = sorted(hyp_by_spk.keys())

    all_hyp_intervals = [iv for ivs in hyp_by_spk.values() for iv in ivs]
    hyp_union = merge_intervals(all_hyp_intervals)

    overlap_matrix = np.zeros((len(ref_spks), len(hyp_spks)), dtype=np.float64)
    for r_i, r_spk in enumerate(ref_spks):
        for c_i, h_spk in enumerate(hyp_spks):
            overlap_matrix[r_i, c_i] = interval_overlap_seconds(ref_by_spk[r_spk], hyp_by_spk[h_spk])

    mapping: dict[str, str] = {}
    matched_overlap: dict[str, float] = {}
    if ref_spks and hyp_spks:
        row_ind, col_ind = linear_sum_assignment(-overlap_matrix)
        for r_i, c_i in zip(row_ind, col_ind):
            ov = float(overlap_matrix[r_i, c_i])
            if ov > 0.0:
                r_spk = ref_spks[r_i]
                mapping[r_spk] = hyp_spks[c_i]
                matched_overlap[r_spk] = ov

    per_ref_speaker: list[dict[str, Any]] = []
    bucket_acc: dict[str, dict[str, float | int]] = {
        b: {
            "speaker_count": 0,
            "matched_speaker_count": 0,
            "ref_speech_seconds": 0.0,
            "any_pred_covered_seconds": 0.0,
            "correctly_attributed_seconds": 0.0,
        }
        for b in ("<=1s", ">1-5s", ">5s", "all")
    }

    for r_spk in ref_spks:
        ref_iv = ref_by_spk[r_spk]
        ref_sec = interval_total_seconds(ref_iv)
        cov_sec = interval_overlap_seconds(ref_iv, hyp_union)
        attr_sec = matched_overlap.get(r_spk, 0.0)
        bucket = _bucket_name_for_duration(ref_sec)

        per_ref_speaker.append(
            {
                "ref_speaker": r_spk,
                "bucket": bucket,
                "ref_speech_seconds": round(ref_sec, 6),
                "any_pred_covered_seconds": round(cov_sec, 6),
                "any_pred_coverage_rate": round(cov_sec / ref_sec, 6) if ref_sec > 0 else None,
                "matched_hyp_speaker": mapping.get(r_spk),
                "correctly_attributed_seconds": round(attr_sec, 6),
                "attribution_accuracy_rate": round(attr_sec / ref_sec, 6) if ref_sec > 0 else None,
            }
        )

        for target_bucket in (bucket, "all"):
            acc = bucket_acc[target_bucket]
            acc["speaker_count"] = int(acc["speaker_count"]) + 1
            if r_spk in mapping:
                acc["matched_speaker_count"] = int(acc["matched_speaker_count"]) + 1
            acc["ref_speech_seconds"] = float(acc["ref_speech_seconds"]) + ref_sec
            acc["any_pred_covered_seconds"] = float(acc["any_pred_covered_seconds"]) + cov_sec
            acc["correctly_attributed_seconds"] = float(acc["correctly_attributed_seconds"]) + attr_sec

    buckets_out: dict[str, dict[str, Any]] = {}
    for b_name, acc in bucket_acc.items():
        ref_s = float(acc["ref_speech_seconds"])
        cov_s = float(acc["any_pred_covered_seconds"])
        attr_s = float(acc["correctly_attributed_seconds"])
        buckets_out[b_name] = {
            "speaker_count": int(acc["speaker_count"]),
            "matched_speaker_count": int(acc["matched_speaker_count"]),
            "ref_speech_seconds": round(ref_s, 6),
            "any_pred_covered_seconds": round(cov_s, 6),
            "any_pred_coverage_rate": round(cov_s / ref_s, 6) if ref_s > 0.0 else None,
            "correctly_attributed_seconds": round(attr_s, 6),
            "attribution_accuracy_rate": round(attr_s / ref_s, 6) if ref_s > 0.0 else None,
        }

    # Count distinct labels before assignment. Overlapping speech can also cause multiple hits.
    def distribution(axis: int) -> dict[str, int]:
        counts = np.count_nonzero(overlap_matrix > 0, axis=axis)
        return {
            "zero": int(np.count_nonzero(counts == 0)),
            "one": int(np.count_nonzero(counts == 1)),
            "multiple": int(np.count_nonzero(counts > 1)),
        }

    return {
        "available": True,
        "hyp_speaker_count": len(hyp_spks),
        "speaker_mapping": mapping,
        "buckets": buckets_out,
        "per_ref_speaker": per_ref_speaker,
        "overlap_counts": {"per_reference": distribution(1), "per_prediction": distribution(0)},
    }


def diagnose_missed_speakers(
    gt_data: dict[str, Any] | list[dict[str, Any]],
    pred_data: dict[str, Any],
    *,
    slice_name: str | None = None,
) -> dict[str, Any]:
    """Diagnose missed/short speakers across GT, diarization_raw, diarization_merged, and final turns.

    - Merges each GT speaker's own overlapping intervals first before bucketing total speech.
    - Performs independent whole-clip 1-to-1 maximum-time-overlap assignment per stage.
    - Returns ``None`` rates when denominator (ref_speech_seconds) is 0.
    - Never fabricates missing stage fields (e.g. missing ``diarization_raw`` stays ``available=False``).
    """
    ref_turns = load_turns_from_benchmark_json(gt_data)
    ref_by_spk = _extract_speaker_intervals(ref_turns)

    raw_items = pred_data.get("diarization_raw") if isinstance(pred_data.get("diarization_raw"), list) else None
    merged_items = (
        pred_data.get("diarization_merged") if isinstance(pred_data.get("diarization_merged"), list) else None
    )
    has_final = isinstance(pred_data.get("turns"), list) or isinstance(pred_data.get("segments"), list)
    final_items = load_diarization_turns_from_benchmark_json(pred_data) if has_final else None

    stages = {
        "diarization_raw": _evaluate_stage_against_ref(ref_by_spk, raw_items),
        "diarization_merged": _evaluate_stage_against_ref(ref_by_spk, merged_items),
        "final": _evaluate_stage_against_ref(ref_by_spk, final_items),
    }

    gt_buckets = {b: {"speaker_count": 0, "ref_speech_seconds": 0.0} for b in ("<=1s", ">1-5s", ">5s", "all")}
    gt_speakers_summary: list[dict[str, Any]] = []
    for spk, ivs in ref_by_spk.items():
        dur = interval_total_seconds(ivs)
        bucket = _bucket_name_for_duration(dur)
        gt_speakers_summary.append(
            {
                "ref_speaker": spk,
                "bucket": bucket,
                "merged_interval_count": len(ivs),
                "ref_speech_seconds": round(dur, 6),
            }
        )
        for tb in (bucket, "all"):
            gt_buckets[tb]["speaker_count"] += 1
            gt_buckets[tb]["ref_speech_seconds"] += dur

    for tb in gt_buckets:
        gt_buckets[tb]["ref_speech_seconds"] = round(gt_buckets[tb]["ref_speech_seconds"], 6)

    return {
        "slice_name": slice_name,
        "backend": pred_data.get("backend"),
        "speaker_counts": {
            "gt": len(ref_by_spk),
            "diarization_raw": stages["diarization_raw"]["hyp_speaker_count"],
            "diarization_merged": stages["diarization_merged"]["hyp_speaker_count"],
            "final": stages["final"]["hyp_speaker_count"],
            "recorded_raw_speakers_detected": pred_data.get("raw_speakers_detected"),
            "recorded_merged_speakers_detected": pred_data.get("merged_speakers_detected"),
            "recorded_speaker_count": pred_data.get("speaker_count"),
        },
        "gt_buckets": gt_buckets,
        "gt_speakers": gt_speakers_summary,
        "stages": stages,
        "clustering_caveat": (
            "diarization_raw is already post-clustering output; speaker count alone cannot prove "
            "mer_cos is the root cause of missed speakers."
        ),
    }


def aggregate_speaker_diagnostics(slice_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate missed-speaker bucket stats across slices (weighted by reference speaker seconds)."""
    agg_stages: dict[str, dict[str, dict[str, Any]]] = {}
    for stage_name in ("diarization_raw", "diarization_merged", "final"):
        available_slices = [r for r in slice_reports if r["stages"][stage_name]["available"]]
        if not available_slices:
            agg_stages[stage_name] = {"available_slices": 0, "buckets": None}
            continue
        stage_buckets: dict[str, dict[str, Any]] = {}
        for b_name in ("<=1s", ">1-5s", ">5s", "all"):
            spk_cnt = sum(r["stages"][stage_name]["buckets"][b_name]["speaker_count"] for r in available_slices)
            matched_cnt = sum(
                r["stages"][stage_name]["buckets"][b_name]["matched_speaker_count"] for r in available_slices
            )
            ref_s = sum(r["stages"][stage_name]["buckets"][b_name]["ref_speech_seconds"] for r in available_slices)
            cov_s = sum(
                r["stages"][stage_name]["buckets"][b_name]["any_pred_covered_seconds"] for r in available_slices
            )
            attr_s = sum(
                r["stages"][stage_name]["buckets"][b_name]["correctly_attributed_seconds"] for r in available_slices
            )
            stage_buckets[b_name] = {
                "speaker_count": spk_cnt,
                "matched_speaker_count": matched_cnt,
                "ref_speech_seconds": round(ref_s, 6),
                "any_pred_covered_seconds": round(cov_s, 6),
                "any_pred_coverage_rate": round(cov_s / ref_s, 6) if ref_s > 0.0 else None,
                "correctly_attributed_seconds": round(attr_s, 6),
                "attribution_accuracy_rate": round(attr_s / ref_s, 6) if ref_s > 0.0 else None,
            }
        agg_stages[stage_name] = {
            "available_slices": len(available_slices),
            "total_slices": len(slice_reports),
            "buckets": stage_buckets,
        }
    return {
        "slice_count": len(slice_reports),
        "stages": agg_stages,
        "slices": slice_reports,
    }


def _infer_quantization_from_models(models: dict[str, Any] | None) -> str:
    if not models:
        return "unknown"
    found: list[str] = []
    for key in sorted(models.keys()):
        low = str(key).lower()
        for tag in ("4bit", "6bit", "8bit", "fp16", "bf16", "int4", "int8"):
            if tag in low:
                found.append(f"{key}:{tag}")
                break
    return "; ".join(found) if found else "unknown"


def build_reuse_metadata(
    inventory_records: list[dict[str, Any]],
    manifest: dict[str, Any],
    manifest_verification: dict[str, Any],
) -> dict[str, Any]:
    """Build A-06 reuse metadata records, explicitly marking absent fields as ``unknown``."""
    by_name = manifest_verification.get("by_name", {})
    audio_format = manifest.get("audio_format") or "unknown"
    channel = manifest.get("channel")

    entries: list[dict[str, Any]] = []
    for rec in inventory_records:
        slice_info = by_name.get(rec["slice_name"]) if rec.get("slice_name") else None
        eff = rec.get("effective_config") if isinstance(rec.get("effective_config"), dict) else None
        models = rec.get("model_revisions") if isinstance(rec.get("model_revisions"), dict) else None
        entries.append(
            {
                "batch": rec["batch"],
                "file": rec["file"],
                "slice_name": rec["slice_name"] or "unknown",
                "backend": rec["backend"] or "unknown",
                "status": rec["status"],
                "execution_mode": "rescore_only_existing_output",
                "audio_sha256_manifest": slice_info["wav_sha256_expected"] if slice_info else "unknown",
                "audio_sha256_current_verified": slice_info["wav_sha256_actual"]
                if slice_info and slice_info.get("wav_match")
                else "unknown",
                "audio_sha256_recorded_at_inference": rec.get("recorded_audio_sha256") or "unknown",
                "audio_hash_inference_status": rec.get("audio_hash_inference_status"),
                "preprocessing": {
                    "manifest_audio_format": audio_format,
                    "manifest_channel": channel if channel is not None else "unknown",
                    "source_offset_seconds": eff.get("offset") if eff and "offset" in eff else "unknown",
                },
                "model_revisions": models if models is not None else "unknown",
                "model_quantization_from_id": _infer_quantization_from_models(models),
                "language": eff.get("language") if eff and eff.get("language") is not None else "unknown",
                "prompt": eff.get("prompt") if eff and eff.get("prompt") is not None else "unknown",
                "effective_config": eff if eff is not None else "unknown",
                "config_sha256": rec.get("config_sha256") or "unknown",
                "git_commit": rec.get("git_commit") or "unknown",
                "git_dirty": rec.get("git_dirty") if rec.get("git_dirty") is not None else "unknown",
                "platform": rec.get("platform") or "unknown",
                "device": rec.get("device") or "unknown",
            }
        )
    return {
        "execution_mode_definitions": {
            "cold_start": "Fresh process including model loading/setup + inference.",
            "warm_inference": "Model already loaded in memory; fresh inference pass.",
            "rescore_only_existing_output": "No model loaded and no inference executed; scoring saved prediction JSONs only.",
        },
        "current_pass_mode": "rescore_only_existing_output",
        "entries": entries,
    }


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.{digits}f}%"


def _fmt_ratio(val: float | None, digits: int = 6) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def _fmt_delta_ratio(val: float | None, digits: int = 6) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.{digits}f}"


def _fmt_delta_pp(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:+.{digits}f} pp"


def _fmt_num(val: float | int | None, digits: int = 3) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    return f"{float(val):.{digits}f}"


def render_inventory_markdown(
    manifest_cmp: dict[str, Any],
    manifest_ver: dict[str, Any],
    inventories: list[dict[str, Any]],
) -> str:
    lines = [
        "# A-01 Source Inventory & Manifest SHA-256 Verification",
        "",
        "## Manifest Comparison",
        f"- Primary manifest: `{manifest_cmp['primary_file']}` (`{manifest_cmp['primary_sha256']}`)",
    ]
    if manifest_cmp["secondary_file"]:
        lines.append(
            f"- Secondary manifest: `{manifest_cmp['secondary_file']}` (`{manifest_cmp['secondary_sha256']}`)"
        )
        lines.append(
            f"- Raw bytes identical: `{manifest_cmp['raw_bytes_identical']}`; "
            f"Parsed JSON identical: `{manifest_cmp['parsed_json_identical']}`"
        )
        if manifest_cmp["differences"]:
            lines.append(f"- Differences: `{', '.join(manifest_cmp['differences'])}`")
    lines.extend(
        [
            "",
            "## Manifest File SHA-256 Verification",
            "| Slice | Synthetic | Audio (s) | Manifest/GT Spk | WAV SHA-256 | GT SHA-256 | Status |",
            "| --- | :---: | ---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in manifest_ver["slices"]:
        lines.append(
            f"| `{s['slice_name']}` | `{s['synthetic_concat']}` | {_fmt_num(s['audio_seconds'], 1)} | "
            f"{s['manifest_speaker_count']}/{_fmt_num(s['gt_speaker_count'])} | "
            f"{'OK' if s['wav_match'] else 'FAIL'} | {'OK' if s['gt_match'] else 'FAIL'} | `{s['status']}` |"
        )

    for inv in inventories:
        lines.extend(
            [
                "",
                f"## Batch `{inv['batch']}` ({inv['valid_count']} valid / {inv['isolated_count']} isolated / {inv['total_count']} total)",
                "| File | Slice | Backend | Guard | Audio (s) | Inference Audio Hash Status | Adj Score | Status | Issues |",
                "| --- | --- | --- | :---: | ---: | --- | :---: | :---: | --- |",
            ]
        )
        for r in inv["records"]:
            issues_str = ", ".join(r["issues"]) if r["issues"] else "-"
            lines.append(
                f"| `{r['file']}` | `{r['slice_name'] or 'unknown'}` | `{r['backend'] or 'unknown'}` | "
                f"`{r['guard_enabled']}` | {_fmt_num(r['audio_seconds'], 1)} | "
                f"`{r['audio_hash_inference_status']}` | {'yes' if r['adjacent_score_file'] else 'no'} | "
                f"`{r['status']}` | {issues_str} |"
            )
    lines.append("")
    return "\n".join(lines)


def render_rescore_markdown(report: dict[str, Any]) -> str:
    sc = report["scorer"]
    lines = [
        "# A-02 M4 Baseline Rescore Report",
        "",
        f"- Execution mode: `{report['execution_mode']}` (no model loading or inference)",
        f"- Scorer: `{sc['scorer_script']}` (`sha256={sc['scorer_script_sha256']}`), "
        f"`{sc['metrics_module']}` (`sha256={sc['metrics_module_sha256']}`), collar=`{sc['collar']}`s",
        f"- Scorer git commit: `{sc['git_commit']}` (`dirty={sc['git_dirty']}`)",
        f"- Scored predictions: `{report['scored_count']}`; Isolated: `{report['isolated_count']}`; "
        f"Total rescore wall time: `{report['total_rescore_elapsed_seconds']:.4f}` s",
        "",
        "## Text-Only Table (最終稿文字)",
        "| Slice | Backend | Text Source | CER (ratio) | CER (%) | Sub | Del | Ins | Edits | Ref Chars | Hyp Chars |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["rows"]:
        tm = row["text_metrics"]
        lines.append(
            f"| `{row['slice_name']}` | `{row['backend']}` | {row['text_source_label']} | "
            f"{_fmt_ratio(tm['cer'])} | {_fmt_pct(tm['cer'])} | {tm['substitutions']} | "
            f"{tm['deletions']} | {tm['insertions']} | {tm['edits']} | {tm['ref_chars']} | {tm['hyp_chars']} |"
        )

    collar_label = f"DER ±{float(sc['collar']):.2f}s"
    lines.extend(
        [
            "",
            "## Full-Transcript Table",
            f"| Slice | Backend | cpCER (ratio) | cpCER (%) | Spk (Ref/Hyp) | {collar_label} | DER 0s | Missed | FA | Conf | Unassigned Chars | Unassigned Words |",
            "| --- | --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["rows"]:
        fm = row["full_metrics"]
        lines.append(
            f"| `{row['slice_name']}` | `{row['backend']}` | {_fmt_ratio(fm['cpcer'])} | {_fmt_pct(fm['cpcer'])} | "
            f"{fm['ref_speakers']}/{fm['hyp_speakers']} | {_fmt_pct(fm['der_collar'])} | {_fmt_pct(fm['der_strict'])} | "
            f"{_fmt_pct(fm['missed_rate'])} | {_fmt_pct(fm['false_alarm_rate'])} | {_fmt_pct(fm['confusion_rate'])} | "
            f"{fm['unassigned_non_event_chars']} | {_fmt_num(fm['unassigned_words_count'])} |"
        )

    lines.extend(
        [
            "",
            "## Old vs New cpCER Diff (6+ decimals) & Unassigned-Char Verification",
            "| Slice | Backend | Old cpCER | New cpCER | Delta (ratio) | Delta (pp) | Edits Diff | Unassigned Chars | Map Changed | Status |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
        ]
    )
    for row in report["rows"]:
        d = row["diff_vs_existing_score"]
        fm = row["full_metrics"]
        lines.append(
            f"| `{row['slice_name']}` | `{row['backend']}` | {_fmt_ratio(d['cpcer_old'])} | {_fmt_ratio(d['cpcer_new'])} | "
            f"{_fmt_delta_ratio(d['cpcer_diff_ratio'])} | {_fmt_delta_pp(d['cpcer_diff_pp'])} | "
            f"{_fmt_num(d['cpcer_edits_diff'])} | {fm['unassigned_non_event_chars']} | "
            f"{'N/A' if d['speaker_mapping_changed'] is None else d['speaker_mapping_changed']} | `{d['status']}` |"
        )

    lines.extend(
        [
            "",
            "## Historical Inference Runtime (Read-Only from Predictions) vs Rescore Elapsed Time",
            "| Slice | Backend | Hist Setup (s) | Hist Processing (s) | Hist RTF | Hist Peak RSS (GiB) | Hist Peak MLX (GiB) | Rescore Elapsed (s) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["rows"]:
        rt = row["historical_runtime"]
        lines.append(
            f"| `{row['slice_name']}` | `{row['backend']}` | {_fmt_num(rt['setup_seconds'], 2)} | "
            f"{_fmt_num(rt['processing_seconds'], 2)} | {_fmt_num(rt['rtf'], 4)} | "
            f"{_fmt_num(rt['peak_process_rss_gib'], 2)} | {_fmt_num(rt['peak_mlx_gib'], 2)} | "
            f"{row['rescore_elapsed_seconds']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _fmt_batch_guard_counts(batch: dict[str, Any]) -> str:
    t = batch.get("triggered_windows_total")
    a = batch.get("adopted_windows_total")
    r = batch.get("reverted_windows_total")
    if t is not None and a is not None and r is not None:
        return f"`{t}/{a}/{r}`"
    ts = batch.get("telemetry_summary")
    if not isinstance(ts, dict):
        return "`unknown/unknown/unknown`"
    n = ts.get("total_pairs", batch.get("paired_count", 0))
    parts = []
    for label, key in (("trig", "triggered"), ("adpt", "adopted"), ("rev", "reverted")):
        meta = ts.get(key, {})
        obs = meta.get("observed_pairs", 0)
        obs_sum = meta.get("observed_sum")
        if obs == 0:
            parts.append(f"{label}=unknown (0/{n})")
        elif obs < n:
            parts.append(f"{label}=unknown (partial {obs_sum} over {obs}/{n} pairs)")
        else:
            parts.append(f"{label}={obs_sum} ({obs}/{n})")
    return f"`{'; '.join(parts)}`"


def render_guard_markdown(report: dict[str, Any]) -> str:
    sc = report.get("scorer") or {}
    collar_val = float(sc.get("collar", 0.25))
    collar_delta_label = f"DER ±{collar_val:.2f}s Δ (pp)"
    lines = [
        "# A-03 Guard OFF vs ON Rescore & Pairing Report",
        "",
        f"- Scorer collar: `±{collar_val:.2f}s` (strict `DER 0s` also reported)",
        f"- Unique independent `(slice, backend)` pairs: `{report['unique_independent_pairs']}`",
        f"- Total paired evaluations (including confirmation reruns): `{report['total_paired_evaluations']}` "
        f"(confirmation reruns: `{report['confirmation_rerun_evaluations']}` — do not count as new independent samples)",
        f"- Orphan confirmations isolated (missing valid primary pair): `{report.get('orphan_confirmation_count', 0)}`",
        f"- Hash-based score reuse: `{report['unique_scores_computed']}` unique scores computed, "
        f"`{report['score_reuse_hits']}` exact-hash reuse hits",
        f"- Total rescore wall time: `{report['total_rescore_elapsed_seconds']:.4f}` s",
        f"- Unpaired OFF predictions: `{len(report['unpaired_off'])}`; Isolated pairs/items: `{len(report['isolated_pairs'])}`",
    ]
    for batch in report["batches"]:
        lines.extend(
            [
                "",
                f"## Batch `{batch['batch']}` (`confirmation_rerun={batch['is_confirmation_rerun']}`, "
                f"`counts_as_new_independent_sample={batch['counts_as_new_independent_sample']}`)",
                f"- Paired: `{batch['paired_count']}`, Triggered/Adopted/Reverted windows: "
                f"{_fmt_batch_guard_counts(batch)}",
                f"- Guard cost: rerun `{_fmt_num(batch['rerun_total_seconds'], 4)}` s + overhead "
                f"`{_fmt_num(batch['guard_overhead_seconds'], 4)}` s = `{_fmt_num(batch['guard_total_seconds'], 4)}` s "
                f"vs matched OFF processing `{_fmt_num(batch['matched_off_processing_seconds'], 3)}` s "
                f"(`{_fmt_pct(batch['guard_cost_ratio_of_off_processing'], 2)}`)",
                "",
                f"| Slice | Backend | CER OFF→ON | ΔCER (pp) | cpCER OFF→ON | ΔcpCER (pp) | {collar_delta_label} | DER 0s Δ (pp) | ΔIns | Trig/Adpt/Rev | Guard Total (s) |",
                "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | :---: | ---: |",
            ]
        )
        for p in batch["pairs"]:
            off_m = p["off_metrics"]
            on_m = p["on_metrics"]
            dm = p["delta_on_minus_off"]
            gt = p["guard_telemetry"] or {}
            tri_vals = [
                str(gt[k]) if isinstance(gt.get(k), int) and not isinstance(gt.get(k), bool) else "N/A"
                for k in ("triggered", "adopted", "reverted")
            ]
            tri = "/".join(tri_vals)
            lines.append(
                f"| `{p['slice_name']}` | `{p['backend']}` | "
                f"{_fmt_pct(off_m['cer'])}→{_fmt_pct(on_m['cer'])} | {_fmt_delta_pp(dm['cer_pp'], 2)} | "
                f"{_fmt_pct(off_m['cpcer'])}→{_fmt_pct(on_m['cpcer'])} | {_fmt_delta_pp(dm['cpcer_pp'], 2)} | "
                f"{_fmt_delta_pp(dm['der_collar_pp'], 2)} | {_fmt_delta_pp(dm['der_strict_pp'], 2)} | "
                f"{dm['insertions']:+d} | {tri} | {_fmt_num(gt.get('guard_total_seconds'), 4)} |"
            )
    lines.append("")
    return "\n".join(lines)


def render_speakers_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# A-04 Missed & Short-Speaker Diagnosis",
        "",
        "> Note: Each GT speaker's own overlapping intervals are merged prior to bucketing. "
        "Each stage (`diarization_raw`, `diarization_merged`, `final`) is matched independently "
        "via whole-clip 1-to-1 maximum-time-overlap assignment. Coverage and attribution rates are "
        "weighted by reference speaker seconds (`N/A` when denominator is 0). "
        "`diarization_raw` is already post-clustering output; speaker counts alone do not prove `mer_cos` is the root cause.",
        "",
        "## Speaker Counts by Stage",
        "| Slice | GT | diarization_raw | diarization_merged | Final |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for s in report["slices"]:
        c = s["speaker_counts"]
        lines.append(
            f"| `{s['slice_name']}` | {c['gt']} | {_fmt_num(c['diarization_raw'])} | "
            f"{_fmt_num(c['diarization_merged'])} | {_fmt_num(c['final'])} |"
        )

    for stage_name in ("diarization_raw", "diarization_merged", "final"):
        lines.extend(
            [
                "",
                f"## Stage `{stage_name}` — Per-Slice Bucket Breakdown",
                "| Slice | Bucket | GT Spk | Matched Spk | Ref Speech (s) | Any-Pred Coverage | 1-to-1 Attribution Acc |",
                "| --- | :---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in report["slices"]:
            st = s["stages"][stage_name]
            if not st["available"]:
                lines.append(f"| `{s['slice_name']}` | all | N/A | N/A | N/A | N/A | N/A |")
                continue
            for b_name in ("<=1s", ">1-5s", ">5s", "all"):
                b = st["buckets"][b_name]
                lines.append(
                    f"| `{s['slice_name']}` | `{b_name}` | {b['speaker_count']} | {b['matched_speaker_count']} | "
                    f"{b['ref_speech_seconds']:.3f} | {_fmt_pct(b['any_pred_coverage_rate'])} | "
                    f"{_fmt_pct(b['attribution_accuracy_rate'])} |"
                )

        lines.extend([
            "",
            "Distinct overlapping labels before matching (zero / one / multiple). "
            "Simultaneous speech can also produce multiple overlaps.",
            "",
            "| Slice | Predictions per reference | References per prediction |",
            "| --- | ---: | ---: |",
        ])
        for item in report["slices"]:
            counts = item["stages"][stage_name].get("overlap_counts")
            cells = [
                " / ".join(str(counts[side][key]) for key in ("zero", "one", "multiple"))
                if counts else "N/A"
                for side in ("per_reference", "per_prediction")
            ]
            lines.append(f"| `{item['slice_name']}` | {cells[0]} | {cells[1]} |")

        agg = report["stages"][stage_name]
        if agg.get("buckets"):
            lines.extend(
                [
                    "",
                    f"### Stage `{stage_name}` — Cross-Slice Weighted Aggregate ({agg['available_slices']} slices)",
                    "| Bucket | GT Spk | Matched Spk | Ref Speech (s) | Any-Pred Coverage | 1-to-1 Attribution Acc |",
                    "| :---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for b_name in ("<=1s", ">1-5s", ">5s", "all"):
                b = agg["buckets"][b_name]
                lines.append(
                    f"| `{b_name}` | {b['speaker_count']} | {b['matched_speaker_count']} | "
                    f"{b['ref_speech_seconds']:.3f} | {_fmt_pct(b['any_pred_coverage_rate'])} | "
                    f"{_fmt_pct(b['attribution_accuracy_rate'])} |"
                )
    lines.append("")
    return "\n".join(lines)


def write_sha256sums(out_dir: Path, filename: str = "SHA256SUMS.txt") -> Path:
    """Write deterministic SHA-256 manifest for all generated files under ``out_dir``."""
    target = out_dir / filename
    lines: list[str] = []
    for path in sorted(p for p in out_dir.rglob("*") if p.is_file() and p != target):
        digest = compute_file_sha256(path)
        rel = path.relative_to(out_dir).as_posix()
        lines.append(f"{digest}  {rel}")
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target
