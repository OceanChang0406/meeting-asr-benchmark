"""Attribute scorer edits (substitutions, deletions, insertions) to time regions of a prediction.

The official scorer reports one CER per file. This diagnostic replays the same optimal edit path and
shows where the errors fall: per time bin and inside an optional focus window. It refuses to
attribute anything unless the replayed operation counts equal the official counts exactly. Reports
hold aggregate numbers only, never transcript text.
"""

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

from src.asr.cohere_guard import cohere_chunk_boundaries, longest_phrase_repeat, longest_same_char_run
from src.diarization.pyannote_runner import load_wav_mono_16k
from src.eval.aishell4 import compute_overlap_stats, crop_turns_to_window
from src.eval.attribution import (
    DEL,
    INS,
    SUB,
    count_edit_ops,
    levenshtein_alignment,
    normalized_char_times,
    timed_edits,
)
from src.eval.metrics import (
    _turns_to_full_text,
    compute_cer,
    load_turns_from_benchmark_json,
    normalize_eval_text,
)

ERROR_KEYS = (SUB, DEL, INS)


def verify_edit_path(ref_turns: list[dict[str, Any]], hyp_turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Replay the edit path and require it to match the official CER counts exactly."""
    ref_text, hyp_text = _turns_to_full_text(ref_turns), _turns_to_full_text(hyp_turns)
    official = compute_cer(ref_text, hyp_text)
    replayed = count_edit_ops(levenshtein_alignment(normalize_eval_text(ref_text), normalize_eval_text(hyp_text)))
    mismatched = [
        official_key
        for official_key, replayed_key in (
            ("edits", "edits"),
            ("substitutions", "substitutions"),
            ("deletions", "deletions"),
            ("insertions", "insertions"),
            ("ref_chars", "ref_len"),
            ("hyp_chars", "hyp_len"),
        )
        if official[official_key] != replayed[replayed_key]
    ]
    if mismatched:
        raise SystemExit(f"Edit path disagrees with the official scorer on {mismatched}; refusing to attribute.")
    return official


def _region_row(
    start: float,
    end: float,
    *,
    ref_times: list[float | None],
    hyp_times: list[float | None],
    hyp_norm: str,
    edits: list[Any],
    ref_turns: list[dict[str, Any]],
    chunk_starts: list[float] | None,
    include_end: bool = False,
) -> dict[str, Any]:
    """Use half-open regions except for the final non-empty region."""
    def contains(time: float | None) -> bool:
        return time is not None and (start <= time < end or (include_end and start < end == time))

    def indexes_inside(times: list[float | None]) -> list[int]:
        return [index for index, time in enumerate(times) if contains(time)]

    ref_inside, hyp_inside = indexes_inside(ref_times), indexes_inside(hyp_times)
    row: dict[str, Any] = {"start": round(start, 3), "end": round(end, 3), "sub": 0, "del": 0, "ins": 0}
    for edit in edits:
        if contains(edit.time):
            row["sub" if edit.op == SUB else "del" if edit.op == DEL else "ins"] += 1
    row["edits"] = row["sub"] + row["del"] + row["ins"]
    row["ref_chars"] = len(ref_inside)
    row["hyp_chars"] = len(hyp_inside)
    row["cer"] = round(row["edits"] / len(ref_inside), 6) if ref_inside else None
    region_text = "".join(hyp_norm[index] for index in hyp_inside)
    row["same_char_run"] = longest_same_char_run(region_text)
    row["phrase_repeat"] = longest_phrase_repeat(region_text)[0]
    if end > start:
        overlap = compute_overlap_stats(crop_turns_to_window(ref_turns, start, end), end - start)
        row["overlap_ratio"] = overlap["overlap_ratio"]
        row["speech_ratio"] = round(overlap["speech_seconds"] / (end - start), 4)
    inside = [round(value, 3) for value in chunk_starts if start <= value < end] if chunk_starts is not None else None
    row["chunks"] = None if inside is None else len(inside)  # None: unknown without audio
    row["chunk_starts"] = inside
    return row


def _whole_file_row(
    official: dict[str, int],
    *,
    hyp_norm: str,
    duration: float,
    ref_turns: list[dict[str, Any]],
    chunk_starts: list[float] | None,
) -> dict[str, Any]:
    """Summary over the complete timeline: the scorer's counts, repetition over the full normalized text
    and overlap over the whole GT timeline. It never depends on the bin width."""
    row = _region_row(0.0, duration, ref_times=[], hyp_times=[], hyp_norm="", edits=[], ref_turns=ref_turns, chunk_starts=chunk_starts)
    row.update({key: official[key] for key in ("edits", "substitutions", "deletions", "insertions", "ref_chars", "hyp_chars")})
    row["sub"], row["del"], row["ins"] = official["substitutions"], official["deletions"], official["insertions"]
    row["cer"] = official["cer"]
    row["same_char_run"] = longest_same_char_run(hyp_norm)
    row["phrase_repeat"] = longest_phrase_repeat(hyp_norm)[0]
    return row


def attribute_prediction(
    gt_data: dict[str, Any] | list[dict[str, Any]],
    pred_data: dict[str, Any],
    *,
    window: tuple[float, float] | None,
    bin_seconds: float,
    audio: Path | None,
) -> dict[str, Any]:
    """Attribute one prediction's errors to bins and to the inside/outside of the focus window."""
    ref_turns = load_turns_from_benchmark_json(gt_data)
    hyp_turns = load_turns_from_benchmark_json(pred_data)
    words = pred_data.get("segments") or None
    official = verify_edit_path(ref_turns, hyp_turns)
    edits = timed_edits(ref_turns, hyp_turns, words)
    ref_times = normalized_char_times(ref_turns)
    hyp_times = normalized_char_times(hyp_turns, words)
    hyp_norm = normalize_eval_text(_turns_to_full_text(hyp_turns))

    if not math.isfinite(bin_seconds) or bin_seconds <= 0:
        raise ValueError("bin_seconds must be finite and positive")
    gt_duration = gt_data.get("audio_seconds") if isinstance(gt_data, dict) else None
    duration = float(
        pred_data.get("audio_seconds") or gt_duration
        or max((float(t["end"]) for t in ref_turns or hyp_turns), default=0.0)
    )
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("Invalid audio duration")
    chunk_starts: list[float] | None = None
    if audio is not None:
        chunk_starts = [span[0] / 16000 for span in cohere_chunk_boundaries(load_wav_mono_16k(audio), 16000)]

    edges = [0.0]
    while edges[-1] + bin_seconds < duration:
        edges.append(edges[-1] + bin_seconds)
    edges.append(duration)
    def region(start: float, end: float) -> dict[str, Any]:
        return _region_row(
            start, end, ref_times=ref_times, hyp_times=hyp_times, hyp_norm=hyp_norm,
            edits=edits, ref_turns=ref_turns, chunk_starts=chunk_starts, include_end=end == duration,
        )

    bins = [region(start, end) for start, end in zip(edges, edges[1:])]
    placed = sum(row["edits"] for row in bins)
    report: dict[str, Any] = {
        "backend": pred_data.get("backend"),
        "audio_seconds": round(duration, 3),
        "official_cer": official,
        "edit_path_verified": True,
        "errors_outside_timeline_or_unplaced": len(edits) - placed,
        "ref_chars_unplaced": sum(1 for time in ref_times if time is None),
        "hyp_chars_unplaced": sum(1 for time in hyp_times if time is None),
        "asr_text_equals_aligned_words": normalize_eval_text(str(pred_data.get("text", ""))) == normalize_eval_text(
            "".join(str(word.get("text", word.get("word", ""))) for word in (words or []))
        )
        if words
        else None,
        "chunk_boundaries_estimated": chunk_starts is not None,
        "bin_seconds": bin_seconds,
        "whole_file": _whole_file_row(official, hyp_norm=hyp_norm, duration=duration, ref_turns=ref_turns, chunk_starts=chunk_starts),
        "bins": bins,
    }
    if window is not None:
        start, end = window
        if not (math.isfinite(start) and math.isfinite(end) and start < end):
            raise ValueError("Invalid attribution window")
        start = min(duration, max(0.0, start))
        end = min(duration, max(0.0, end))

        report["window"] = {"start": start, "end": end, "inside": region(start, end), "outside": [region(0.0, start), region(end, duration)]}
    return report


def _format_row(label: str, row: dict[str, Any]) -> str:
    cer = f"{row['cer']:.2%}" if row.get("cer") is not None else "n/a"
    return (
        f"| {label} | {row['ref_chars']} | {row['edits']} | {row['sub']} | {row['del']} | {row['ins']} | {cer} | "
        f"{row['same_char_run']} | {row['phrase_repeat']} | {row.get('overlap_ratio', 0.0):.2%} | {'unknown' if row.get('chunks') is None else row['chunks']} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gt", type=Path, help="Ground Truth JSON path")
    parser.add_argument("predictions", type=Path, nargs="+", help="Prediction JSON paths")
    parser.add_argument("--window", type=float, nargs=2, metavar=("START", "END"), default=None, help="Focus window in seconds")
    parser.add_argument("--bin-seconds", type=float, default=15.0, help="Width of the uniform time bins")
    parser.add_argument("--audio", type=Path, default=None, help="16 kHz mono WAV, to mark estimated ASR chunk boundaries")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON report")
    args = parser.parse_args()

    if not math.isfinite(args.bin_seconds) or args.bin_seconds <= 0:
        parser.error("--bin-seconds must be positive")
    window = None
    if args.window is not None:
        if not (0.0 <= args.window[0] < args.window[1] < math.inf):
            parser.error("--window must satisfy 0 <= START < END")
        window = (args.window[0], args.window[1])

    gt_data = json.loads(args.gt.read_text(encoding="utf-8"))
    reports = []
    for pred_path in args.predictions:
        pred_data = json.loads(pred_path.read_text(encoding="utf-8"))
        reports.append(
            {
                "file": pred_path.name,
                **attribute_prediction(gt_data, pred_data, window=window, bin_seconds=args.bin_seconds, audio=args.audio),
            }
        )

    header = "| Region | Ref chars | Edits | Sub | Del | Ins | CER | Same-char run | Phrase repeat | GT overlap | Chunks |"
    separator = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for report in reports:
        print(f"\n## `{report['file']}` ({report['backend']}) — edit path verified against the scorer")
        print(header)
        print(separator)
        print(_format_row("whole file", report["whole_file"]))
        if "window" in report:
            focus = report["window"]
            print(_format_row(f"inside [{focus['start']}, {focus['end']})", focus["inside"]))
        for index, row in enumerate(report["bins"]):
            print(_format_row(f"bin {index} [{row['start']}, {row['end']})", row))
        print(f"\nErrors outside the timeline or unplaced: {report['errors_outside_timeline_or_unplaced']}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"gt": args.gt.name, "window": window, "bin_seconds": args.bin_seconds, "results": reports}
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
