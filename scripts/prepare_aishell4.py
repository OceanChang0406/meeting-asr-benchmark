"""Download and preprocess public AISHELL-4 test sessions into reproducible benchmark slices."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any

# Avoid hf-xet chunk reconstruction stalls when downloading large FLAC files.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark import load_dotenv
from src.eval.aishell4 import (
    DURATION_TOLERANCE_SECONDS,
    build_aishell4_gt_payload,
    compute_overlap_stats,
    crop_turns_to_window,
    find_densest_overlap_window,
    gt_pairing_problems,
    parse_textgrid,
)

DATASET_REPO = "AISHELL/AISHELL-4"
SOURCE_URLS = {
    "huggingface": "https://huggingface.co/datasets/AISHELL/AISHELL-4",
    "openslr": "https://www.openslr.org/111/",
}

DEFAULT_RAW_DIR = REPO_ROOT / "data" / "public" / "aishell4" / "raw"
DEFAULT_AUDIO_DIR = REPO_ROOT / "data" / "public" / "aishell4" / "audio"
DEFAULT_GT_DIR = REPO_ROOT / "data" / "public" / "aishell4" / "gt"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "public" / "aishell4" / "manifest.json"


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def download_test_metadata(raw_dir: Path, *, allow_online: bool) -> list[str]:
    """Download all test TextGrid + RTTM files from AISHELL/AISHELL-4 (tiny metadata files)."""
    from huggingface_hub import HfApi, hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    if allow_online:
        api = HfApi()
        files = api.list_repo_files(DATASET_REPO, repo_type="dataset")
        meta_files = sorted(
            f for f in files if f.startswith("test/TextGrid/") and f.endswith((".TextGrid", ".rttm"))
        )
        for rel in meta_files:
            hf_hub_download(
                DATASET_REPO,
                rel,
                repo_type="dataset",
                local_dir=str(raw_dir),
            )
    sessions = sorted(p.stem for p in (raw_dir / "test" / "TextGrid").glob("*.TextGrid"))
    if not sessions:
        raise RuntimeError(f"No AISHELL-4 TextGrid files found under {raw_dir}; pass --allow-online")
    return sessions


def download_session_flac(raw_dir: Path, session_id: str, *, allow_online: bool) -> Path:
    """Ensure test/wav/<session_id>.flac is present locally and return its path."""
    rel = f"test/wav/{session_id}.flac"
    local_path = raw_dir / rel
    if local_path.exists():
        return local_path
    if not allow_online:
        raise FileNotFoundError(f"Missing cached FLAC {local_path}; pass --allow-online")

    from huggingface_hub import hf_hub_download

    hf_hub_download(
        DATASET_REPO,
        rel,
        repo_type="dataset",
        local_dir=str(raw_dir),
    )
    return local_path


def extract_mono_wav_slice(
    flac_path: Path,
    out_wav: Path,
    *,
    channel: int = 0,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> float:
    """Extract a fixed channel from multi-channel FLAC and save as 16 kHz mono 16-bit PCM WAV."""
    with sf.SoundFile(str(flac_path), mode="r") as src:
        sr = src.samplerate
        if sr != 16000:
            raise ValueError(f"Expected 16000 Hz audio in {flac_path}, got {sr}")
        start_frame = max(0, int(round(start_sec * sr)))
        total_frames = len(src)
        stop_frame = total_frames if end_sec is None else min(total_frames, int(round(end_sec * sr)))
        if stop_frame <= start_frame:
            raise ValueError(f"Invalid frame range [{start_frame}, {stop_frame}] for {flac_path}")

        src.seek(start_frame)
        frames_to_read = stop_frame - start_frame
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as dst:
            dst.setnchannels(1)
            dst.setsampwidth(2)
            dst.setframerate(16000)
            remaining = frames_to_read
            while remaining > 0:
                chunk_size = min(remaining, 16000 * 30)
                data = src.read(chunk_size, dtype="int16", always_2d=True)
                if data.shape[0] == 0:
                    break
                if channel >= data.shape[1]:
                    raise ValueError(f"Channel {channel} out of range for shape {data.shape}")
                mono = np.ascontiguousarray(data[:, channel])
                dst.writeframes(mono.tobytes())
                remaining -= data.shape[0]
    return (stop_frame - start_frame) / float(sr)


def concat_wavs_and_turns(
    parts: list[tuple[Path, list[dict[str, Any]], float, str]],
    out_wav: Path,
    target_seconds: float = 3600.0,
) -> tuple[float, list[dict[str, Any]], list[str]]:
    """Concatenate natural WAV sessions up to target_seconds (synthetic stress-test only)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    combined_turns: list[dict[str, Any]] = []
    session_ids: list[str] = []
    elapsed = 0.0

    with wave.open(str(out_wav), "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(16000)
        for wav_path, turns, dur, sess_id in parts:
            if elapsed >= target_seconds:
                break
            take = min(dur, target_seconds - elapsed)
            take_frames = int(round(take * 16000))
            with wave.open(str(wav_path), "rb") as src:
                assert (src.getframerate(), src.getnchannels(), src.getsampwidth()) == (16000, 1, 2)
                frames = src.readframes(take_frames)
                dst.writeframes(frames)
            actual_take = len(frames) / 2.0 / 16000.0
            session_ids.append(sess_id)
            for t in turns:
                s = max(0.0, float(t["start"]))
                e = min(actual_take, float(t["end"]))
                if e <= s:
                    continue
                combined_turns.append(
                    {
                        "start": round(elapsed + s, 4),
                        "end": round(elapsed + e, 4),
                        "speaker": f"{sess_id}_{t['speaker']}",
                        "text": t["text"],
                    }
                )
            elapsed += actual_take

    combined_turns.sort(key=lambda t: (t["start"], t["end"], t["speaker"]))
    return elapsed, combined_turns, session_ids


def pick_sessions(meta: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Deterministically pick ideal test sessions for the 5 benchmark slices."""
    # Prefer S_R003S01C01 (balanced 5-speaker, 3.6% overlap) if present, else shortest balanced session.
    balanced = [m for m in meta if 0.02 <= m["overlap_ratio"] <= 0.06]
    by_short = sorted(balanced or meta, key=lambda m: (m["duration"], m["session_id"]))
    by_overlap = sorted(meta, key=lambda m: (-m["overlap_ratio"], m["session_id"]))
    medium_candidates = [m for m in (balanced or meta) if 900.0 <= m["duration"] <= 2400.0]
    medium_sess = (
        sorted(medium_candidates, key=lambda m: (m["duration"], m["session_id"]))[0]
        if medium_candidates
        else by_short[0]
    )
    return {
        "short_session": by_short[0],
        "overlap_session": by_overlap[0],
        "medium_session": medium_sess,
    }


def _find_smoke_window(turns: list[dict[str, Any]], duration: float, width: float = 45.0) -> tuple[float, float]:
    """Find a 45s window with >=2 active speakers and moderate speech density."""
    best = (0.0, min(width, duration))
    best_score = (-1, -1.0)
    pos = 0.0
    while pos + width <= duration + 1e-6:
        cropped = crop_turns_to_window(turns, pos, pos + width)
        spks = len({t["speaker"] for t in cropped})
        chars = sum(len(t["text"]) for t in cropped)
        score = (spks, float(chars))
        if spks >= 2 and score > best_score and chars <= 260:
            best_score = score
            best = (pos, pos + width)
        pos += 15.0
    return round(best[0], 3), round(best[1], 3)


def _rel_or_abs(path: Path) -> str:
    """Return REPO_ROOT-relative POSIX path when inside the repo, else the resolved path string."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def _manifest_path(rel: str) -> Path:
    """Resolve a manifest path: absolute stays as is, relative is against REPO_ROOT."""
    path = Path(rel)
    return path if path.is_absolute() else REPO_ROOT / path


def verify_slices(manifest_path: Path, slice_names: list[str]) -> list[str]:
    """Compare slice files on disk with the manifest digests, durations and pairing.

    Returns one message per problem; an empty list means every named slice is verified.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_name = {entry["slice_name"]: entry for entry in manifest["slices"]}
    problems: list[str] = []
    for name in slice_names:
        entry = by_name.get(name)
        if entry is None:
            problems.append(f"{name}: slice missing from manifest")
            continue
        wav_path = _manifest_path(entry["wav_relpath"])
        gt_path = _manifest_path(entry["gt_relpath"])
        digest_problems = []
        for kind, path, digest_key in (("audio", wav_path, "wav_sha256"), ("gt", gt_path, "gt_sha256")):
            if not path.is_file():
                digest_problems.append(f"{name}: {kind} file missing")
            elif sha256_file(path) != entry[digest_key]:
                digest_problems.append(f"{name}: {kind} SHA-256 mismatch")
        problems.extend(digest_problems)
        if digest_problems:
            continue

        with wave.open(str(wav_path), "rb") as wf:
            seconds = wf.getnframes() / float(wf.getframerate())
        if abs(seconds - float(entry["audio_seconds"])) > DURATION_TOLERANCE_SECONDS:
            problems.append(f"{name}: audio lasts {seconds:.3f}s, manifest says {entry['audio_seconds']}s")
        gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))
        problems.extend(
            f"{name}: {problem}"
            for problem in gt_pairing_problems(gt_payload, audio_filename=wav_path.name, audio_seconds=seconds)
        )
    return problems


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--channel", type=int, default=0, help="Mic array channel index (0-7)")
    parser.add_argument("--allow-online", action="store_true", help="Download missing files from Hugging Face")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check existing slice files against the manifest; never downloads or writes",
    )
    parser.add_argument(
        "--slices",
        nargs="+",
        default=None,
        help="Slice names for --verify-only (default: every slice in the manifest)",
    )
    args = parser.parse_args()

    if args.slices is not None and not args.verify_only:
        parser.error("--slices is only valid with --verify-only")
    if args.verify_only:
        names = args.slices or [
            entry["slice_name"] for entry in json.loads(args.manifest.read_text(encoding="utf-8"))["slices"]
        ]
        problems = verify_slices(args.manifest, names)
        for line in problems:
            print(f"MISMATCH: {line}")
        if problems:
            raise SystemExit(1)
        print(f"Verified {len(names)} slice(s) against {args.manifest}")
        return

    sessions = download_test_metadata(args.raw_dir, allow_online=args.allow_online)
    parsed_meta: list[dict[str, Any]] = []
    for sid in sessions:
        tg_path = args.raw_dir / "test" / "TextGrid" / f"{sid}.TextGrid"
        parsed = parse_textgrid(tg_path)
        stats = compute_overlap_stats(parsed["turns"], parsed["duration"])
        parsed_meta.append(
            {
                "session_id": sid,
                "tg_path": tg_path,
                "duration": parsed["duration"],
                "speakers": parsed["speakers"],
                "turns": parsed["turns"],
                **stats,
            }
        )

    picks = pick_sessions(parsed_meta)
    short_m = picks["short_session"]
    overlap_m = picks["overlap_session"]
    medium_m = picks["medium_session"]

    needed_ids: list[str] = []
    for s in [short_m["session_id"], overlap_m["session_id"], medium_m["session_id"]]:
        if s not in needed_ids:
            needed_ids.append(s)
    # Add extra short/medium sessions if needed to reach >= 3600s for 60m synthetic stress test
    total_avail = sum(m["duration"] for m in parsed_meta if m["session_id"] in needed_ids)
    for m in sorted(parsed_meta, key=lambda x: (x["duration"], x["session_id"])):
        if total_avail >= 3600.0:
            break
        if m["session_id"] not in needed_ids:
            needed_ids.append(m["session_id"])
            total_avail += m["duration"]

    flacs: dict[str, Path] = {}
    for sid in needed_ids:
        flacs[sid] = download_session_flac(args.raw_dir, sid, allow_online=args.allow_online)

    by_id = {m["session_id"]: m for m in parsed_meta}
    slices_meta: list[dict[str, Any]] = []

    def record_natural_slice(name: str, sid: str, w_start: float, w_end: float, purpose: str) -> None:
        m = by_id[sid]
        wav_out = args.audio_dir / f"{name}.wav"
        gt_out = args.gt_dir / f"{name}_gt.json"
        actual_dur = extract_mono_wav_slice(
            flacs[sid], wav_out, channel=args.channel, start_sec=w_start, end_sec=w_end
        )
        turns = crop_turns_to_window(m["turns"], w_start, w_start + actual_dur)
        gt_payload = build_aishell4_gt_payload(
            slice_name=name,
            audio_filename=wav_out.name,
            duration=actual_dur,
            turns=turns,
            session_ids=[sid],
            channel=args.channel,
            window_start=w_start,
            window_end=round(w_start + actual_dur, 4),
            synthetic_concat=False,
            purpose=purpose,
            source_urls=SOURCE_URLS,
        )
        gt_out.parent.mkdir(parents=True, exist_ok=True)
        gt_out.write_text(json.dumps(gt_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        slices_meta.append(
            {
                "slice_name": name,
                "purpose": purpose,
                "synthetic_concat": False,
                "session_ids": [sid],
                "source_flac": f"test/wav/{sid}.flac",
                "source_flac_sha256": sha256_file(flacs[sid]),
                "channel": args.channel,
                "window_start": w_start,
                "window_end": round(w_start + actual_dur, 4),
                "audio_seconds": round(actual_dur, 3),
                "speaker_count": gt_payload["speaker_count"],
                "overlap_seconds": gt_payload["overlap_seconds"],
                "overlap_ratio": gt_payload["overlap_ratio"],
                "wav_relpath": _rel_or_abs(wav_out),
                "wav_sha256": sha256_file(wav_out),
                "gt_relpath": _rel_or_abs(gt_out),
                "gt_sha256": sha256_file(gt_out),
            }
        )

    smoke_s, smoke_e = _find_smoke_window(short_m["turns"], short_m["duration"], width=45.0)
    record_natural_slice("smoke_45s", short_m["session_id"], smoke_s, smoke_e, "smoke_test")

    short_e = min(short_m["duration"], 240.0)
    record_natural_slice("short_4m", short_m["session_id"], 0.0, short_e, "short_ab_accuracy")

    ov_s, ov_e, _ = find_densest_overlap_window(overlap_m["turns"], overlap_m["duration"], window_seconds=180.0)
    record_natural_slice("overlap_3m", overlap_m["session_id"], ov_s, ov_e, "multi_speaker_overlap_accuracy")

    med_dur = min(medium_m["duration"], 1500.0)
    record_natural_slice("medium_25m", medium_m["session_id"], 0.0, med_dur, "medium_stability_and_throughput")

    # 60m synthetic concatenated stress-test slice (strictly separate from natural accuracy eval)
    full_parts: list[tuple[Path, list[dict[str, Any]], float, str]] = []
    for sid in needed_ids:
        full_wav = args.raw_dir / f"{sid}_ch{args.channel}.wav"
        if not full_wav.exists():
            dur_s = extract_mono_wav_slice(flacs[sid], full_wav, channel=args.channel)
        else:
            with wave.open(str(full_wav), "rb") as w:
                dur_s = w.getnframes() / float(w.getframerate())
        full_parts.append((full_wav, by_id[sid]["turns"], dur_s, sid))

    long_wav = args.audio_dir / "long_60m_synthetic.wav"
    long_gt = args.gt_dir / "long_60m_synthetic_gt.json"
    long_dur, long_turns, long_sids = concat_wavs_and_turns(full_parts, long_wav, target_seconds=3600.0)
    long_payload = build_aishell4_gt_payload(
        slice_name="long_60m_synthetic",
        audio_filename=long_wav.name,
        duration=long_dur,
        turns=long_turns,
        session_ids=long_sids,
        channel=args.channel,
        window_start=0.0,
        window_end=round(long_dur, 4),
        synthetic_concat=True,
        purpose="stress_test_only",
        source_urls=SOURCE_URLS,
    )
    long_gt.parent.mkdir(parents=True, exist_ok=True)
    long_gt.write_text(json.dumps(long_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    slices_meta.append(
        {
            "slice_name": "long_60m_synthetic",
            "purpose": "stress_test_only",
            "synthetic_concat": True,
            "session_ids": long_sids,
            "source_flacs": [f"test/wav/{sid}.flac" for sid in long_sids],
            "source_flac_sha256": {sid: sha256_file(flacs[sid]) for sid in long_sids},
            "channel": args.channel,
            "window_start": 0.0,
            "window_end": round(long_dur, 4),
            "audio_seconds": round(long_dur, 3),
            "speaker_count": long_payload["speaker_count"],
            "overlap_seconds": long_payload["overlap_seconds"],
            "overlap_ratio": long_payload["overlap_ratio"],
            "wav_relpath": _rel_or_abs(long_wav),
            "wav_sha256": sha256_file(long_wav),
            "gt_relpath": _rel_or_abs(long_gt),
            "gt_sha256": sha256_file(long_gt),
        }
    )

    manifest = {
        "dataset": DATASET_REPO,
        "source_urls": SOURCE_URLS,
        "license": "Apache-2.0 (HF) / CC BY-SA 4.0 (OpenSLR 111)",
        "audio_format": "16 kHz mono 16-bit PCM WAV",
        "channel": args.channel,
        "test_sessions_scanned": len(parsed_meta),
        "slices": slices_meta,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(slices_meta)} AISHELL-4 slices -> {args.manifest}")


if __name__ == "__main__":
    main()
