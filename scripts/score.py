"""Score benchmark prediction JSONs against a Ground Truth JSON (CER / cpCER / DER)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.metrics import (
    _turns_to_full_text,
    compute_cer,
    compute_cpcer,
    compute_der,
    find_boundary_straddling_turns,
    load_diarization_turns_from_benchmark_json,
    load_turns_from_benchmark_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gt", type=Path, help="Ground Truth JSON path")
    parser.add_argument("predictions", type=Path, nargs="+", help="Prediction JSON paths")
    parser.add_argument("--window-start", type=float, default=None, help="Optional slice start (s)")
    parser.add_argument("--window-end", type=float, default=None, help="Optional slice end (s)")
    parser.add_argument("--collar", type=float, default=0.25, help="DER forgiveness collar (s)")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON report")
    args = parser.parse_args()

    if args.collar < 0:
        parser.error("--collar must be >= 0")
    if (
        args.window_start is not None
        and args.window_end is not None
        and args.window_start >= args.window_end
    ):
        parser.error("--window-start must be < --window-end")

    gt_data = json.loads(args.gt.read_text(encoding="utf-8"))
    # Ground Truth timestamps are already relative to the clip unless explicitly windowed.
    ref_turns = load_turns_from_benchmark_json(gt_data)
    ref_full_text = _turns_to_full_text(ref_turns)

    rows: list[dict] = []
    for pred_path in args.predictions:
        pred_data = json.loads(pred_path.read_text(encoding="utf-8"))
        if pred_data.get("text_only") is True:
            if args.window_start is not None or args.window_end is not None:
                parser.error("Text-only predictions do not support time windows")
            text = pred_data.get("text")
            if not isinstance(text, str) or not text.strip():
                parser.error("Missing text-only prediction")
            rows.append(dict(file=pred_path.name, backend=pred_data.get("backend", pred_path.stem),
                             rtf=round(float(pred_data["rtf"]), 4) if "rtf" in pred_data else None,
                             cer=compute_cer(ref_full_text, text),
                             cpcer=None, der_collar=None, der_strict=None, ref_speakers=None,
                             hyp_speakers=None, boundary_straddling_count=None, boundary_straddling_turns=None))
            continue
        hyp_turns = load_turns_from_benchmark_json(
            pred_data,
            window_start=args.window_start,
            window_end=args.window_end,
        )
        hyp_diar_turns = load_diarization_turns_from_benchmark_json(
            pred_data,
            window_start=args.window_start,
            window_end=args.window_end,
        )
        hyp_full_text = _turns_to_full_text(hyp_turns)

        cer_res = compute_cer(ref_full_text, hyp_full_text)
        cpcer_res = compute_cpcer(ref_turns, hyp_turns)
        der_collar_res = compute_der(ref_turns, hyp_diar_turns, collar=args.collar)
        der_strict_res = compute_der(ref_turns, hyp_diar_turns, collar=0.0)
        straddling = find_boundary_straddling_turns(
            pred_data,
            window_start=args.window_start,
            window_end=args.window_end,
        )
        if straddling:
            print(
                f"WARNING: {pred_path.name} has {len(straddling)} turn(s) straddling window "
                f"[{args.window_start}, {args.window_end}] (e.g. {straddling[0]['start']}-{straddling[0]['end']}s)",
                file=sys.stderr,
            )

        rows.append(
            {
                "file": pred_path.name,
                "backend": pred_data.get("backend", pred_path.stem),
                "rtf": round(float(pred_data["rtf"]), 4) if "rtf" in pred_data else None,
                "ref_speakers": len(der_collar_res["ref_speakers"]),
                "hyp_speakers": len(der_collar_res["hyp_speakers"]),
                "boundary_straddling_count": len(straddling),
                "boundary_straddling_turns": straddling,
                "cer": cer_res,
                "cpcer": cpcer_res,
                "der_collar": der_collar_res,
                "der_strict": der_strict_res,
            }
        )

    collar_label = f"DER (±{args.collar:.2f}s)"
    print(f"| Prediction | Backend | Spk (Ref/Hyp) | CER | cpCER | {collar_label} | DER (0s) | Missed | FA | Conf |")
    print("| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        dc = row["der_collar"]
        if dc is None:
            print(f"| `{row['file']}` | `{row['backend']}` | N/A | {row['cer']['cer']:.2%} |" + " N/A |" * 6)
            continue
        print(
            f"| `{row['file']}` | `{row['backend']}` | "
            f"{row['ref_speakers']}/{row['hyp_speakers']} | "
            f"{row['cer']['cer']:.2%} | {row['cpcer']['cpcer']:.2%} | "
            f"{dc['der']:.2%} | {row['der_strict']['der']:.2%} | "
            f"{dc['missed_rate']:.2%} | {dc['false_alarm_rate']:.2%} | {dc['confusion_rate']:.2%} |"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "gt": args.gt.name,
            "window_start": args.window_start,
            "window_end": args.window_end,
            "collar": args.collar,
            "results": rows,
        }
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
