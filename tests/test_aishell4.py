import tempfile
import unittest
from pathlib import Path

from scripts.prepare_aishell4 import REPO_ROOT, _rel_or_abs

from src.eval.aishell4 import (
    build_aishell4_gt_payload,
    clean_aishell4_text,
    compute_overlap_stats,
    crop_turns_to_window,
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


if __name__ == "__main__":
    unittest.main()
