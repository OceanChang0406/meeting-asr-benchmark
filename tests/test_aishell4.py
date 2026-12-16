import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.prepare_aishell4 import REPO_ROOT, _rel_or_abs, main as prepare_main, sha256_file, verify_slices

from src.eval.aishell4 import (
    build_aishell4_gt_payload,
    clean_aishell4_text,
    compute_overlap_stats,
    crop_turns_to_window,
    gt_pairing_problems,
    parse_rttm,
    parse_textgrid,
)
from src.eval.metrics import load_turns_from_benchmark_json

SAMPLE_LONG_TG = """File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 12.0
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "001-M"
        xmin = 0
        xmax = 12.0
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 1.5
            text = ""
        intervals [2]:
            xmin = 1.5
            xmax = 5.0
            text = "大家好<sil>今天<%>開會"
        intervals [3]:
            xmin = 5.0
            xmax = 12.0
            text = "<noise>"
    item [2]:
        class = "IntervalTier"
        name = "002-F"
        xmin = 0
        xmax = 12.0
        intervals: size = 2
        intervals [1]:
            xmin = 4.0
            xmax = 8.0
            text = "同意開始"
        intervals [2]:
            xmin = 8.0
            xmax = 12.0
            text = "<SIL>"
"""

SAMPLE_SHORT_TG = """File type = "ooTextFile"
Object class = "TextGrid"
0
10.0
<exists>
2
"IntervalTier"
"001-M"
0
10.0
2
1.0
4.0
"測試<sil>一"
4.0
10.0
""
"IntervalTier"
"002-F"
0
10.0
1
3.0
6.0
"測試二"
"""


class TestAishell4(unittest.TestCase):
    def test_clean_aishell4_text_strips_tags(self):
        self.assertEqual(clean_aishell4_text("大家好<sil>今天<%>開會"), "大家好今天開會")
        self.assertEqual(clean_aishell4_text("<noise><SIL>"), "")

    def test_parse_textgrid_long_and_short(self):
        parsed_long = parse_textgrid(SAMPLE_LONG_TG)
        self.assertEqual(parsed_long["speakers"], ["001-M", "002-F"])
        self.assertEqual(len(parsed_long["turns"]), 2)
        self.assertEqual(parsed_long["turns"][0]["text"], "大家好今天開會")

        parsed_short = parse_textgrid(SAMPLE_SHORT_TG)
        self.assertEqual(len(parsed_short["turns"]), 2)
        self.assertEqual(parsed_short["turns"][0]["text"], "測試一")

    def test_parse_rttm_and_overlap_stats(self):
        rttm = "SPEAKER S1 1 1.500 3.500 <NA> <NA> 001-M <NA> <NA>\nSPEAKER S1 1 4.000 4.000 <NA> <NA> 002-F <NA> <NA>\n"
        turns = parse_rttm(rttm)
        self.assertEqual(len(turns), 2)
        stats = compute_overlap_stats(turns, 10.0)
        self.assertAlmostEqual(stats["overlap_seconds"], 1.0, places=3)
        self.assertAlmostEqual(stats["speech_seconds"], 6.5, places=3)

    def test_crop_turns_and_score_schema_compatibility(self):
        parsed = parse_textgrid(SAMPLE_LONG_TG)
        cropped = crop_turns_to_window(parsed["turns"], 2.0, 7.0)
        self.assertEqual(len(cropped), 2)
        self.assertAlmostEqual(cropped[0]["start"], 0.0, places=3)
        self.assertAlmostEqual(cropped[0]["end"], 3.0, places=3)
        self.assertAlmostEqual(cropped[1]["start"], 2.0, places=3)
        self.assertAlmostEqual(cropped[1]["end"], 5.0, places=3)

        gt = build_aishell4_gt_payload(
            slice_name="smoke",
            audio_filename="smoke.wav",
            duration=5.0,
            turns=cropped,
            session_ids=["S1"],
            channel=0,
            window_start=2.0,
            window_end=7.0,
            synthetic_concat=False,
            purpose="smoke_test",
            source_urls={"huggingface": "https://huggingface.co/datasets/AISHELL/AISHELL-4"},
        )
        loaded = load_turns_from_benchmark_json(gt)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]["speaker"], "001-M")

    def test_rel_or_abs_handles_relative_and_external_paths(self):
        inside = Path("data/public/aishell4/audio/smoke_45s.wav")
        self.assertEqual(_rel_or_abs(REPO_ROOT / inside), "data/public/aishell4/audio/smoke_45s.wav")
        with tempfile.TemporaryDirectory() as tmpdir:
            ext = Path(tmpdir) / "smoke_45s.wav"
            self.assertEqual(_rel_or_abs(ext), str(ext.resolve()))

    def test_gt_pairing_problems_name_the_file_and_duration_they_disagree_on(self):
        gt = {"audio": "smoke_45s.wav", "audio_seconds": 45.0}
        self.assertEqual(gt_pairing_problems(gt, audio_filename="smoke_45s.wav", audio_seconds=45.0), [])
        self.assertEqual(gt_pairing_problems(gt, audio_filename="smoke_45s.wav", audio_seconds=44.99), [])
        self.assertEqual(
            gt_pairing_problems(gt, audio_filename="short_4m.wav", audio_seconds=45.0),
            ["GT was built for 'smoke_45s.wav', not 'short_4m.wav'"],
        )
        self.assertEqual(
            gt_pairing_problems(gt, audio_filename="smoke_45s.wav", audio_seconds=44.9),
            ["GT covers 45.0s of audio, which lasts 44.900s"],
        )
        self.assertEqual(
            gt_pairing_problems(gt, audio_filename="short_4m.wav", audio_seconds=44.9),
            ["GT was built for 'smoke_45s.wav', not 'short_4m.wav'", "GT covers 45.0s of audio, which lasts 44.900s"],
        )
        # A GT that records neither field, or a boolean where a duration belongs, has nothing to check.
        self.assertEqual(gt_pairing_problems({"turns": []}, audio_filename="x.wav", audio_seconds=1.0), [])
        self.assertEqual(gt_pairing_problems({"audio_seconds": True}, audio_filename="x.wav", audio_seconds=1.0), [])

    def test_verify_slices_reports_each_mismatch_without_cascading(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            entry = _write_slice_fixture(root, "smoke")
            manifest = root / "manifest.json"

            _write_manifest(manifest, [entry])
            self.assertEqual(verify_slices(manifest, ["smoke"]), [])

            _write_manifest(manifest, [entry], audio_seconds=2.0)
            self.assertEqual(verify_slices(manifest, ["smoke"]), ["smoke: audio lasts 1.000s, manifest says 2.0s"])

            _write_manifest(manifest, [entry], gt_audio="other.wav")
            self.assertEqual(verify_slices(manifest, ["smoke"]), ["smoke: GT was built for 'other.wav', not 'smoke.wav'"])

            # Every scenario starts from intact files on disk.
            _write_slice_fixture(root, "smoke")
            _write_manifest(manifest, [entry])
            wav = Path(entry["wav_relpath"])
            wav.write_bytes(wav.read_bytes()[:-2] + b"\xff\xff")
            self.assertEqual(verify_slices(manifest, ["smoke"]), ["smoke: audio SHA-256 mismatch"])

            _write_slice_fixture(root, "smoke")
            Path(entry["gt_relpath"]).unlink()
            self.assertEqual(verify_slices(manifest, ["smoke"]), ["smoke: gt file missing"])

            _write_slice_fixture(root, "smoke")
            _write_manifest(manifest, [entry])
            self.assertEqual(verify_slices(manifest, ["smoke", "overlap"]), ["overlap: slice missing from manifest"])

    def test_verify_only_cli_never_downloads_and_exits_non_zero_on_a_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            entry = _write_slice_fixture(repo / "data" / "public" / "aishell4", "smoke")
            # The published manifest stores paths relative to the repository root.
            entry["wav_relpath"] = "data/public/aishell4/smoke.wav"
            entry["gt_relpath"] = "data/public/aishell4/smoke_gt.json"
            manifest = repo / "manifest.json"
            _write_manifest(manifest, [entry])

            def run(*argv: str) -> str:
                with (
                    patch("scripts.prepare_aishell4.download_test_metadata", side_effect=AssertionError("downloaded")),
                    patch("scripts.prepare_aishell4.download_session_flac", side_effect=AssertionError("downloaded")),
                    patch("scripts.prepare_aishell4.REPO_ROOT", repo),
                    patch.object(sys, "argv", ["prepare_aishell4.py", *argv]),
                    contextlib.redirect_stdout(io.StringIO()) as out,
                ):
                    prepare_main()
                return out.getvalue()

            self.assertIn("Verified 1 slice(s)", run("--verify-only", "--manifest", str(manifest), "--slices", "smoke"))
            (repo / entry["gt_relpath"]).unlink()
            with self.assertRaises(SystemExit) as ctx:
                run("--verify-only", "--manifest", str(manifest), "--slices", "smoke")
            self.assertEqual(ctx.exception.code, 1)
            with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stderr(io.StringIO()):
                run("--slices", "smoke")  # --slices means nothing without --verify-only
            self.assertEqual(ctx.exception.code, 2)


def _write_manifest(path: Path, entries: list[dict], **override) -> None:
    """Write a manifest; keyword overrides give the first slice entry a wrong value, as a stale manifest would."""
    first = dict(entries[0])
    if "gt_audio" in override:
        gt_path = Path(first["gt_relpath"])
        gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_payload["audio"] = override["gt_audio"]
        gt_path.write_text(json.dumps(gt_payload, ensure_ascii=False), encoding="utf-8")
        first["gt_sha256"] = sha256_file(gt_path)
    first.update({key: value for key, value in override.items() if key in first})
    path.write_text(json.dumps({"slices": [first, *entries[1:]]}, ensure_ascii=False), encoding="utf-8")


def _write_slice_fixture(root: Path, name: str) -> dict:
    """One second of silence, a matching GT payload and their digests, recorded the way prepare_aishell4.py does."""
    import wave

    root.mkdir(parents=True, exist_ok=True)
    wav = root / f"{name}.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)
    gt = root / f"{name}_gt.json"
    gt.write_text(
        json.dumps(
            build_aishell4_gt_payload(
                slice_name=name,
                audio_filename=wav.name,
                duration=1.0,
                turns=[{"start": 0.0, "end": 1.0, "speaker": "001-M", "text": "測試"}],
                session_ids=["SYNTHETIC"],
                channel=0,
                window_start=0.0,
                window_end=1.0,
                synthetic_concat=False,
                purpose="unit_test",
                source_urls={},
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "slice_name": name,
        "wav_relpath": str(wav),
        "wav_sha256": sha256_file(wav),
        "gt_relpath": str(gt),
        "gt_sha256": sha256_file(gt),
        "audio_seconds": 1.0,
    }


if __name__ == "__main__":
    unittest.main()
