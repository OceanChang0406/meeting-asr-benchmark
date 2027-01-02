"""Canonical P-009C v0.1 three-layer session schema, edits, persistence, and exporters."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.app import SESSION_SCHEMA_VERSION
from src.app.display import ConverterFn, format_display_text, resolve_s2tw_converter

VALID_LAYERS: tuple[str, ...] = ("raw", "display", "edited")
VALID_EXPORT_FORMATS: tuple[str, ...] = ("txt", "md", "srt", "json")
FORMAT_EXTENSIONS: dict[str, str] = {
    "txt": "txt",
    "md": "md",
    "srt": "srt",
    "json": "json",
}
REQUIRED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {"schema_version", "source", "settings", "provenance", "speakers", "edit_history", "turns"}
)
REQUIRED_TURN_KEYS: frozenset[str] = frozenset(
    {"id", "start", "end", "speaker", "original_speaker", "speaker_override", "raw", "display", "edited"}
)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_finite_num(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def _validate_single_line_label(val: Any, field_name: str) -> str:
    """Require a non-empty single-line speaker ID or display name (no CR/LF)."""
    if not isinstance(val, str):
        raise ValueError(f"{field_name} must be a string")
    if "\n" in val or "\r" in val:
        raise ValueError(f"{field_name} cannot contain newline characters")
    cleaned = val.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be non-empty")
    return cleaned


_GT_STEM_RE = re.compile(r"(?:^|[._-])gt(?:[._-]|$)", re.IGNORECASE)


def _is_gt_path_candidate(candidate: Path) -> bool:
    name_lower = candidate.name.lower()
    if name_lower.endswith("_gt.json") or name_lower.endswith("_gt_final.json"):
        return True
    if candidate.suffix.lower() == ".json" and _GT_STEM_RE.search(candidate.stem):
        return True
    parts_lower = [p.lower() for p in candidate.parts]
    if "ground_truth" in parts_lower:
        return True
    for i in range(len(parts_lower) - 1):
        if parts_lower[i] == "aishell4" and parts_lower[i + 1] == "gt":
            return True
    return False


def assert_not_gt_path(path: Path) -> None:
    """Block saving user sessions or exports to evaluation Ground Truth paths."""
    resolved = path.resolve(strict=False)
    if _is_gt_path_candidate(path) or _is_gt_path_candidate(resolved):
        raise ValueError(f"Refusing to write user review/export output to GT path: {path}")


def resolve_canonical_speaker(speaker_id: str, speakers: dict[str, Any]) -> str:
    """Follow ``merged_into`` links to the canonical speaker ID with cycle detection."""
    cur = str(speaker_id)
    seen: set[str] = set()
    while True:
        if cur in seen:
            raise ValueError(f"Speaker merge cycle detected involving {cur!r}")
        seen.add(cur)
        meta = speakers.get(cur)
        if not isinstance(meta, dict):
            return cur
        target = meta.get("merged_into")
        if target is None or target == "":
            return cur
        cur = str(target)


def resolve_effective_speaker_id(turn: dict[str, Any], speakers: dict[str, Any]) -> str:
    """Return effective canonical speaker ID for a turn (override -> merge chain)."""
    base = turn.get("speaker_override")
    chosen = str(base) if base is not None and str(base).strip() else str(turn["original_speaker"])
    return resolve_canonical_speaker(chosen, speakers)


def resolve_speaker_label(turn: dict[str, Any], speakers: dict[str, Any]) -> str:
    """Return human-readable display label for a turn's effective speaker."""
    canonical = resolve_effective_speaker_id(turn, speakers)
    meta = speakers.get(canonical)
    if isinstance(meta, dict):
        name = meta.get("display_name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return canonical


def resolve_turn_text(turn: dict[str, Any], layer: str) -> str:
    """Resolve turn text for a layer.

    For ``edited``, ``None`` falls back to ``display`` while ``""`` means explicit deletion.
    """
    if layer not in VALID_LAYERS:
        raise ValueError(f"Unsupported layer {layer!r}; expected one of {VALID_LAYERS}")
    if layer == "raw":
        return str(turn["raw"])
    if layer == "display":
        return str(turn["display"])
    edited = turn.get("edited")
    return str(turn["display"]) if edited is None else str(edited)


def _sync_turn_speakers(session: dict[str, Any]) -> None:
    speakers = session["speakers"]
    for turn in session["turns"]:
        turn["speaker"] = resolve_effective_speaker_id(turn, speakers)


def _ensure_speaker_entry(speakers: dict[str, Any], speaker_id: str) -> None:
    if speaker_id not in speakers:
        speakers[speaker_id] = {"display_name": speaker_id, "merged_into": None}


def build_session(
    *,
    benchmark_result: dict[str, Any],
    source_meta: dict[str, Any],
    settings: dict[str, Any],
    provenance: dict[str, Any] | None = None,
    protected_terms: Sequence[str] = (),
    converter_fn: ConverterFn | None = None,
    converter_name: str | None = None,
    version_tag: str = "v1",
) -> dict[str, Any]:
    """Create a validated three-layer ``p009c.session.v1`` session dict from benchmark output."""
    raw_turns = benchmark_result.get("turns")
    if not isinstance(raw_turns, list):
        raise ValueError("benchmark_result must contain a list under 'turns'")

    # Resolve converter once for the whole session so status/warning are consistent.
    if converter_fn is None:
        resolved_conv, resolved_name, resolved_warn = resolve_s2tw_converter()
    else:
        resolved_conv, resolved_name, resolved_warn = converter_fn, converter_name or "custom:s2tw", None

    speakers: dict[str, dict[str, Any]] = {}
    turns: list[dict[str, Any]] = []
    display_warning = resolved_warn
    display_status = "converted" if resolved_conv is not None else "fallback_original"
    effective_converter = resolved_name

    for idx, rt in enumerate(raw_turns):
        if not isinstance(rt, dict):
            raise ValueError(f"Malformed turn at index {idx}")
        start, end = rt.get("start"), rt.get("end")
        if not (_is_finite_num(start) and _is_finite_num(end) and float(start) >= 0.0 and float(end) > float(start)):
            raise ValueError(f"Invalid turn interval at index {idx}: start={start!r}, end={end!r}")
        raw_text = str(rt.get("text", ""))
        spk_raw = rt.get("speaker")
        spk = _validate_single_line_label(spk_raw, f"turn[{idx}].speaker") if spk_raw is not None and str(spk_raw).strip() else "UNKNOWN"
        _ensure_speaker_entry(speakers, spk)

        disp = format_display_text(
            raw_text,
            protected_terms=protected_terms,
            converter_fn=resolved_conv,
            converter_name=resolved_name,
            resolve_converter=False,
            fallback_warning=resolved_warn,
        )
        if disp["status"] != "converted":
            display_status = disp["status"]
            effective_converter = disp["converter"]
            if disp["warning"]:
                display_warning = disp["warning"]

        turns.append(
            {
                "id": f"t{idx:04d}",
                "start": round(float(start), 4),
                "end": round(float(end), 4),
                "speaker": spk,
                "original_speaker": spk,
                "speaker_override": None,
                "raw": raw_text,
                "display": disp["display"],
                "edited": None,
            }
        )

    session: dict[str, Any] = {
        "schema_version": SESSION_SCHEMA_VERSION,
        "version_tag": version_tag,
        "created_at_utc": _now_utc_iso(),
        "source": copy.deepcopy(source_meta),
        "settings": {
            **copy.deepcopy(settings),
            "display_converter": effective_converter,
            "display_status": display_status,
            "display_warning": display_warning,
            "protected_terms": list(protected_terms),
        },
        "provenance": copy.deepcopy(provenance if provenance is not None else benchmark_result.get("provenance", {})),
        "speakers": dict(sorted(speakers.items())),
        "edit_history": [],
        "turns": turns,
    }
    validate_session(session)
    return session


def validate_session(session: dict[str, Any]) -> None:
    """Validate structure, invariants, and acyclic speaker merges of a session dict."""
    if not isinstance(session, dict):
        raise ValueError("Session must be a JSON object")
    missing = REQUIRED_TOP_LEVEL_KEYS - set(session.keys())
    if missing:
        raise ValueError(f"Session missing required keys: {sorted(missing)}")
    if session["schema_version"] != SESSION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported session schema_version {session['schema_version']!r}; expected {SESSION_SCHEMA_VERSION!r}"
        )
    source = session["source"]
    if not isinstance(source, dict):
        raise ValueError("session['source'] must be an object")
    max_audio_sec: float | None = None
    if "audio_seconds" in source and source["audio_seconds"] is not None:
        raw_dur = source["audio_seconds"]
        if not _is_finite_num(raw_dur) or float(raw_dur) <= 0.0:
            raise ValueError(f"Invalid source audio_seconds: {raw_dur!r}")
        max_audio_sec = float(raw_dur)

    speakers = session["speakers"]
    if not isinstance(speakers, dict):
        raise ValueError("session['speakers'] must be an object")
    for spk_id, meta in speakers.items():
        _validate_single_line_label(spk_id, "speaker_id")
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid speaker entry for {spk_id!r}")
        if "display_name" in meta and meta["display_name"] is not None:
            _validate_single_line_label(meta["display_name"], f"speakers[{spk_id!r}].display_name")
        merged_into = meta.get("merged_into")
        if merged_into is not None:
            _validate_single_line_label(merged_into, f"speakers[{spk_id!r}].merged_into")
        resolve_canonical_speaker(spk_id, speakers)

    if not isinstance(session["edit_history"], list):
        raise ValueError("session['edit_history'] must be a list")

    turns = session["turns"]
    if not isinstance(turns, list):
        raise ValueError("session['turns'] must be a list")
    seen_ids: set[str] = set()
    prev_start: float | None = None
    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError(f"Turn {idx} must be an object")
        t_missing = REQUIRED_TURN_KEYS - set(turn.keys())
        if t_missing:
            raise ValueError(f"Turn {idx} missing keys: {sorted(t_missing)}")
        tid = turn["id"]
        if not isinstance(tid, str) or not tid or tid in seen_ids:
            raise ValueError(f"Invalid or duplicate turn id at index {idx}: {tid!r}")
        seen_ids.add(tid)
        if not (_is_finite_num(turn["start"]) and _is_finite_num(turn["end"]) and float(turn["start"]) >= 0.0 and float(turn["end"]) > float(turn["start"])):
            raise ValueError(f"Invalid timestamps in turn {tid!r}: {turn['start']}..{turn['end']}")
        start_f = float(turn["start"])
        end_f = float(turn["end"])
        if prev_start is not None and start_f < prev_start - 1e-6:
            raise ValueError(f"Non-monotonic turn start in {tid!r}: {start_f} < {prev_start}")
        if max_audio_sec is not None and end_f > max_audio_sec + 1e-3:
            raise ValueError(f"Turn {tid!r} end {end_f} exceeds source audio_seconds {max_audio_sec}")
        prev_start = start_f
        if not isinstance(turn["raw"], str) or not isinstance(turn["display"], str):
            raise ValueError(f"Turn {tid!r} raw and display must be strings")
        if turn["edited"] is not None and not isinstance(turn["edited"], str):
            raise ValueError(f"Turn {tid!r} edited must be null or string")
        if turn["speaker_override"] is not None:
            _validate_single_line_label(turn["speaker_override"], f"turn[{tid!r}].speaker_override")
        _validate_single_line_label(turn["original_speaker"], f"turn[{tid!r}].original_speaker")
        _validate_single_line_label(turn["speaker"], f"turn[{tid!r}].speaker")


def _find_turn(session: dict[str, Any], turn_id: str) -> dict[str, Any]:
    for turn in session["turns"]:
        if turn["id"] == turn_id:
            return turn
    raise KeyError(f"Turn not found: {turn_id!r}")


def set_turn_edited_text(session: dict[str, Any], turn_id: str, text: str | None) -> None:
    """Set edited text (``None`` reverts to display; ``""`` marks explicit deletion)."""
    if text is not None and not isinstance(text, str):
        raise ValueError("edited text must be a string or None")
    turn = _find_turn(session, turn_id)
    prev = turn["edited"]
    if prev == text:
        return
    turn["edited"] = text
    session["edit_history"].append(
        {"action": "edit_text", "turn_id": turn_id, "before": prev, "after": text, "at_utc": _now_utc_iso()}
    )


def reassign_turn_speaker(session: dict[str, Any], turn_id: str, new_speaker: str | None) -> None:
    """Override a single turn's speaker (``None`` reverts to ``original_speaker``)."""
    turn = _find_turn(session, turn_id)
    cleaned: str | None = None
    if new_speaker is not None:
        cleaned = _validate_single_line_label(new_speaker, "new_speaker")
        _ensure_speaker_entry(session["speakers"], cleaned)
    prev = turn["speaker_override"]
    if prev == cleaned:
        return
    turn["speaker_override"] = cleaned
    turn["speaker"] = resolve_effective_speaker_id(turn, session["speakers"])
    session["edit_history"].append(
        {
            "action": "reassign_speaker",
            "turn_id": turn_id,
            "before": prev,
            "after": cleaned,
            "at_utc": _now_utc_iso(),
        }
    )


def rename_speaker(session: dict[str, Any], speaker_id: str, display_name: str) -> None:
    """Set a speaker's human-readable display name without changing canonical IDs."""
    sid = _validate_single_line_label(speaker_id, "speaker_id")
    name = _validate_single_line_label(display_name, "display_name")
    _ensure_speaker_entry(session["speakers"], sid)
    prev = session["speakers"][sid]["display_name"]
    if prev == name:
        return
    session["speakers"][sid]["display_name"] = name
    session["edit_history"].append(
        {"action": "rename_speaker", "speaker_id": sid, "before": prev, "after": name, "at_utc": _now_utc_iso()}
    )


def merge_speakers(session: dict[str, Any], src_speaker: str, dst_speaker: str) -> None:
    """Non-destructively merge ``src_speaker`` into ``dst_speaker`` with cycle protection."""
    src = _validate_single_line_label(src_speaker, "src_speaker")
    dst = _validate_single_line_label(dst_speaker, "dst_speaker")
    if src == dst:
        raise ValueError(f"Invalid speaker merge: {src!r} -> {dst!r}")
    speakers = session["speakers"]
    _ensure_speaker_entry(speakers, src)
    _ensure_speaker_entry(speakers, dst)
    # Test proposed link for cycles before committing
    trial = copy.deepcopy(speakers)
    trial[src]["merged_into"] = dst
    resolve_canonical_speaker(src, trial)
    prev = speakers[src]["merged_into"]
    if prev == dst:
        return
    speakers[src]["merged_into"] = dst
    _sync_turn_speakers(session)
    session["edit_history"].append(
        {"action": "merge_speakers", "speaker_id": src, "before": prev, "after": dst, "at_utc": _now_utc_iso()}
    )


def unmerge_speaker(session: dict[str, Any], speaker_id: str) -> None:
    """Revert ``merged_into`` for a speaker and recompute effective turn labels."""
    sid = str(speaker_id).strip()
    if sid not in session["speakers"]:
        raise KeyError(f"Unknown speaker: {sid!r}")
    prev = session["speakers"][sid]["merged_into"]
    if prev is None:
        return
    session["speakers"][sid]["merged_into"] = None
    _sync_turn_speakers(session)
    session["edit_history"].append(
        {"action": "unmerge_speaker", "speaker_id": sid, "before": prev, "after": None, "at_utc": _now_utc_iso()}
    )


def revert_all_edits(session: dict[str, Any]) -> None:
    """Restore every turn and speaker label to the original non-edited state."""
    for turn in session["turns"]:
        turn["edited"] = None
        turn["speaker_override"] = None
        turn["speaker"] = turn["original_speaker"]
    orig_ids = {t["original_speaker"] for t in session["turns"]}
    restored_speakers = {
        sid: {"display_name": sid, "merged_into": None}
        for sid in sorted(orig_ids)
    }
    session["speakers"] = restored_speakers
    session["edit_history"].append({"action": "revert_all", "at_utc": _now_utc_iso()})


def compute_workload_stats(session: dict[str, Any]) -> dict[str, Any]:
    """Summarize manual review edits separately from automatic ASR/diarization metrics."""
    turns = session["turns"]
    speakers = session["speakers"]
    return {
        "total_turns": len(turns),
        "text_edited_turns": sum(1 for t in turns if t["edited"] is not None and t["edited"] != ""),
        "explicitly_deleted_turns": sum(1 for t in turns if t["edited"] == ""),
        "speaker_reassigned_turns": sum(1 for t in turns if t["speaker_override"] is not None),
        "renamed_speakers": sum(1 for sid, meta in speakers.items() if meta.get("display_name") != sid),
        "merged_speakers": sum(1 for meta in speakers.values() if meta.get("merged_into") is not None),
        "edit_history_events": len(session["edit_history"]),
    }


def apply_client_update(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge editable client changes while keeping immutable fields locked server-side."""
    if not isinstance(incoming, dict):
        raise ValueError("Update payload must be a JSON object")

    updated = copy.deepcopy(existing)

    # Reject attempts to mutate immutable source/raw/timestamp fields when provided.
    if "schema_version" in incoming and incoming["schema_version"] != existing["schema_version"]:
        raise ValueError("Immutable field 'schema_version' cannot be changed")
    for imm_key in ("source", "provenance"):
        if imm_key in incoming and incoming[imm_key] != existing[imm_key]:
            raise ValueError(f"Immutable field {imm_key!r} cannot be changed")

    if "speakers" in incoming:
        inc_spk = incoming["speakers"]
        if not isinstance(inc_spk, dict):
            raise ValueError("speakers must be an object")
        # Ensure all new speakers exist first, validate merges & renames cleanly
        trial_speakers = copy.deepcopy(updated["speakers"])
        for sid, meta in inc_spk.items():
            sid_clean = _validate_single_line_label(sid, "speaker_id")
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid speaker update for {sid!r}")
            disp = _validate_single_line_label(meta.get("display_name", sid_clean), f"speakers[{sid_clean!r}].display_name")
            merged_into_raw = meta.get("merged_into")
            merged_into: str | None = None
            if merged_into_raw is not None:
                merged_into = _validate_single_line_label(merged_into_raw, f"speakers[{sid_clean!r}].merged_into")
            if merged_into == sid_clean:
                raise ValueError(f"Speaker {sid_clean!r} cannot merge into itself")
            trial_speakers[sid_clean] = {"display_name": disp, "merged_into": merged_into}
        for sid in trial_speakers:
            resolve_canonical_speaker(sid, trial_speakers)
        # Two-pass merge update so valid direction reversals (e.g. B->A flipped to A->B) never false-cycle.
        for sid, meta in trial_speakers.items():
            _ensure_speaker_entry(updated["speakers"], sid)
            rename_speaker(updated, sid, meta["display_name"])
        for sid, meta in trial_speakers.items():
            target = meta["merged_into"]
            cur = updated["speakers"][sid]["merged_into"]
            if cur is not None and cur != target:
                unmerge_speaker(updated, sid)
        for sid, meta in trial_speakers.items():
            target = meta["merged_into"]
            if target is not None and updated["speakers"][sid]["merged_into"] != target:
                merge_speakers(updated, sid, target)

    if "turns" in incoming:
        inc_turns = incoming["turns"]
        if not isinstance(inc_turns, list) or len(inc_turns) != len(existing["turns"]):
            raise ValueError("Turns list length cannot be altered; use edited='' for explicit deletion")
        by_id = {t["id"]: t for t in existing["turns"]}
        updated_by_id = {t["id"]: t for t in updated["turns"]}
        seen_inc_ids: set[str] = set()
        for inc_t in inc_turns:
            if not isinstance(inc_t, dict) or inc_t.get("id") not in by_id:
                raise ValueError("Unknown or malformed turn in update payload")
            tid = str(inc_t["id"])
            if tid in seen_inc_ids:
                raise ValueError(f"Duplicate turn id in update payload: {tid!r}")
            seen_inc_ids.add(tid)
            orig = by_id[tid]
            for imm_t_key in ("start", "end", "raw", "display", "original_speaker"):
                if imm_t_key in inc_t and inc_t[imm_t_key] != orig[imm_t_key]:
                    raise ValueError(f"Immutable turn field {imm_t_key!r} cannot be changed on {tid}")
            if "edited" in inc_t:
                ed = inc_t["edited"]
                if ed is not None and not isinstance(ed, str):
                    raise ValueError("edited text must be a string or None")
                target_turn = updated_by_id[tid]
                prev_ed = target_turn["edited"]
                if prev_ed != ed:
                    target_turn["edited"] = ed
                    updated["edit_history"].append(
                        {"action": "edit_text", "turn_id": tid, "before": prev_ed, "after": ed, "at_utc": _now_utc_iso()}
                    )
            if "speaker_override" in inc_t:
                new_spk = inc_t["speaker_override"]
                cleaned: str | None = None
                if new_spk is not None:
                    cleaned = _validate_single_line_label(new_spk, "new_speaker")
                    _ensure_speaker_entry(updated["speakers"], cleaned)
                target_turn = updated_by_id[tid]
                prev_ov = target_turn["speaker_override"]
                if prev_ov != cleaned:
                    target_turn["speaker_override"] = cleaned
                    target_turn["speaker"] = resolve_effective_speaker_id(target_turn, updated["speakers"])
                    updated["edit_history"].append(
                        {
                            "action": "reassign_speaker",
                            "turn_id": tid,
                            "before": prev_ov,
                            "after": cleaned,
                            "at_utc": _now_utc_iso(),
                        }
                    )

    _sync_turn_speakers(updated)
    validate_session(updated)
    return updated


def save_session_atomic(session: dict[str, Any], path: Path, *, overwrite: bool = True) -> None:
    """Validate and atomically write a session JSON file (refuses ``*_gt.json``)."""
    assert_not_gt_path(path)
    validate_session(session)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Session file already exists (pass --overwrite to replace): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".session_", suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(session, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_session(path: Path) -> dict[str, Any]:
    """Load and validate a saved ``p009c.session.v1`` JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_session(data)
    return data


def _format_mmss(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}.{ms // 10:02d}"
    return f"{m:02d}:{s:02d}.{ms // 10:02d}"


def _format_srt_time(milliseconds: int) -> str:
    ms_total = max(0, int(milliseconds))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _sanitize_export_text(text: str) -> str:
    """Collapse embedded newlines so readable TXT/MD/SRT exports stay structurally intact."""
    return re.sub(r"\s*[\r\n]+\s*", " ", text).strip()


def export_session(session: dict[str, Any], *, layer: str = "edited", fmt: str = "txt") -> str:
    """Render a session into TXT, Markdown, SRT, or full three-layer JSON.

    Contract (P-009C.md):
      - TXT: one line per non-deleted turn: ``講者　正文``
      - Markdown: one paragraph per non-deleted turn: ``時間　講者　正文``
      - SRT: sequential 1-based index, millisecond range, ``講者　正文``
      - JSON: full reopenable three-layer session with ``exported_layer`` metadata
      - ``raw`` / ``display`` exports preserve ``original_speaker``; ``edited`` uses resolved label
    """
    validate_session(session)
    if layer not in VALID_LAYERS:
        raise ValueError(f"Unsupported layer {layer!r}; expected one of {VALID_LAYERS}")
    if fmt not in VALID_EXPORT_FORMATS:
        raise ValueError(f"Unsupported format {fmt!r}; expected one of {VALID_EXPORT_FORMATS}")

    speakers = session["speakers"]
    if fmt == "json":
        payload = copy.deepcopy(session)
        payload["exported_layer"] = layer
        payload["exported_at_utc"] = _now_utc_iso()
        return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    entries: list[tuple[float, float, str, str]] = []
    for turn in session["turns"]:
        raw_layer_text = resolve_turn_text(turn, layer)
        if raw_layer_text == "":
            # Explicitly deleted in edited layer (or empty raw/display) -> omit from readable exports.
            continue
        text = _sanitize_export_text(raw_layer_text)
        if text == "":
            continue
        raw_label = resolve_speaker_label(turn, speakers) if layer == "edited" else str(turn["original_speaker"])
        label = _sanitize_export_text(raw_label)
        entries.append((float(turn["start"]), float(turn["end"]), label, text))

    if fmt == "txt":
        return "\n".join(f"{label}\u3000{text}" for _, _, label, text in entries) + ("\n" if entries else "")

    if fmt == "md":
        return (
            "\n\n".join(f"{_format_mmss(start)}\u3000{label}\u3000{text}" for start, _, label, text in entries)
            + ("\n" if entries else "")
        )

    # SRT
    blocks: list[str] = []
    for idx, (start, end, label, text) in enumerate(entries, 1):
        s_ms = int(round(start * 1000))
        e_ms = int(round(end * 1000))
        if e_ms <= s_ms:
            e_ms = s_ms + 1
        blocks.append(f"{idx}\n{_format_srt_time(s_ms)} --> {_format_srt_time(e_ms)}\n{label}\u3000{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_export(
    session: dict[str, Any],
    out_path: Path,
    *,
    layer: str = "edited",
    fmt: str = "txt",
    overwrite: bool = False,
) -> int:
    """Write an exported transcript atomically, refusing ``*_gt.json`` and silent overwrites."""
    assert_not_gt_path(out_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Export file already exists (pass --overwrite to replace): {out_path}")
    rendered = export_session(session, layer=layer, fmt=fmt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".export_", suffix=out_path.suffix, dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return len(rendered.encode("utf-8"))
