import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.build_gt_reviewer import (
    build_reviewer_payload,
    compute_playback_offset,
    compute_playback_range,
)

from src.eval.metrics import (
    compute_cer,
    compute_cpcer,
    compute_der,
    find_boundary_straddling_turns,
    levenshtein_counts,
    load_diarization_turns_from_benchmark_json,
    load_turns_from_benchmark_json,
    normalize_eval_text,
)


class TestEvalMetrics(unittest.TestCase):
    def test_cpcer_keeps_unassigned_hallucination(self):
        ref = [dict(start=0, end=1, text="甲", speaker="__unassigned__")]
        hyp = ref + [dict(start=1, end=2, text="乙乙乙乙", speaker=None)]
        result = compute_cpcer(ref, hyp)
        self.assertEqual(result["hyp_chars"], 5)
        self.assertEqual(result["hyp_speakers"], ["__unassigned__"])
        self.assertEqual(result["cpcer"], compute_cer("甲", "甲乙乙乙乙")["cer"])

    def test_cpcer_unassigned_text_cannot_match_reference(self):
        ref = [dict(start=0, end=2, speaker="A", text="你好世界")]
        hyp = [dict(ref[0], speaker=None)]
        result = compute_cpcer(ref, hyp)
        self.assertEqual(result["speaker_mapping"], {})
        self.assertEqual(result["hyp_speakers"], [])
        self.assertEqual((result["edits"], result["hyp_chars"], result["cpcer"]), (8, 4, 2.0))
        empty = compute_cpcer([], hyp)
        self.assertEqual((empty["edits"], empty["hyp_chars"], empty["cpcer"]), (4, 4, 1.0))

    def test_normalize_eval_text(self):
        self.assertEqual(
            normalize_eval_text("[Silence] 你好，Wiegand-26！ OK? [Environmental Sounds]"),
            "你好wiegand26ok",
        )

    def test_levenshtein_counts(self):
        # cat -> cut (1 sub), cats -> cut (1 sub + 1 del)
        c1 = levenshtein_counts("cat", "cut")
        self.assertEqual((c1["edits"], c1["substitutions"], c1["deletions"], c1["insertions"]), (1, 1, 0, 0))
        c2 = levenshtein_counts("cats", "cuat")
        self.assertEqual(c2["edits"], 2)

    def test_compute_cer(self):
        self.assertEqual(compute_cer("你好，世界！", "你好世界")["cer"], 0.0)
        res = compute_cer("你好世界", "你早世")
        # 1 sub + 1 del = 2 edits / 4 chars = 0.5
        self.assertAlmostEqual(res["cer"], 0.5, places=4)
        self.assertEqual(compute_cer("", "")["cer"], 0.0)
        self.assertEqual(compute_cer("", "多字")["cer"], 1.0)

    def test_compute_cpcer_permutation_invariant_and_mismatch(self):
        ref_turns = [
            {"start": 0.0, "end": 2.0, "speaker": "A", "text": "請問這是幾號門禁"},
            {"start": 2.5, "end": 4.0, "speaker": "B", "text": "我們用的是韋根協議"},
        ]
        # Swapped speaker labels should still yield 0.0 cpCER.
        hyp_swapped = [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_02", "text": "請問這是幾號門禁"},
            {"start": 2.5, "end": 4.0, "speaker": "SPEAKER_01", "text": "我們用的是韋根協議"},
        ]
        res_ok = compute_cpcer(ref_turns, hyp_swapped)
        self.assertEqual(res_ok["cpcer"], 0.0)
        self.assertEqual(res_ok["speaker_mapping"], {"A": "SPEAKER_02", "B": "SPEAKER_01"})

        # Over-splitting speaker B into 2 speakers adds deletion+insertion edits for the unmapped shard.
        hyp_split = [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_01", "text": "請問這是幾號門禁"},
            {"start": 2.5, "end": 3.2, "speaker": "SPEAKER_02", "text": "我們用的是"},
            {"start": 3.2, "end": 4.0, "speaker": "SPEAKER_03", "text": "韋根協議"},
        ]
        res_split = compute_cpcer(ref_turns, hyp_split)
        self.assertGreater(res_split["cpcer"], 0.3)

    def test_compute_der_mapping_collar_and_overlap(self):
        ref_turns = [
            {"start": 1.0, "end": 4.0, "speaker": "A"},
            {"start": 3.0, "end": 6.0, "speaker": "B"},  # 1s overlap on [3, 4]
        ]
        # Identical intervals with different speaker names -> DER = 0.0
        hyp_same = [
            {"start": 1.0, "end": 4.0, "speaker": "SPEAKER_02"},
            {"start": 3.0, "end": 6.0, "speaker": "SPEAKER_01"},
        ]
        res_zero = compute_der(ref_turns, hyp_same, collar=0.0)
        self.assertEqual(res_zero["der"], 0.0)
        self.assertAlmostEqual(res_zero["total_ref_speech_sec"], 6.0, places=3)

        # Boundary jitter of 0.15s around 1.0/4.0 is forgiven by collar=0.25s, caught by collar=0.0s.
        ref_single = [{"start": 1.0, "end": 5.0, "speaker": "A"}]
        hyp_jitter = [{"start": 1.15, "end": 5.15, "speaker": "S0"}]
        res_forgiven = compute_der(ref_single, hyp_jitter, collar=0.25)
        res_strict = compute_der(ref_single, hyp_jitter, collar=0.0)
        self.assertEqual(res_forgiven["der"], 0.0)
        self.assertAlmostEqual(res_strict["der"], 0.075, places=3)

        # Speaker confusion on non-collar speech
        hyp_confused = [
            {"start": 1.0, "end": 3.0, "speaker": "S0"},
            {"start": 3.0, "end": 5.0, "speaker": "S1"},
        ]
        res_conf = compute_der(ref_single, hyp_confused, collar=0.0)
        self.assertAlmostEqual(res_conf["confusion_rate"], 0.5, places=3)
        self.assertAlmostEqual(res_conf["der"], 0.5, places=3)

    def test_load_turns_from_benchmark_json_formats(self):
        cohere_data = {
            "backend": "cohere-2b-senko",
            "turns": [{"start": 5.0, "end": 12.0, "speaker": "SPEAKER_01", "text": "前好嗎"}],
            "segments": [
                {"start": 5.0, "end": 5.5, "speaker": "SPEAKER_01", "text": "前"},
                {"start": 10.2, "end": 10.6, "speaker": "SPEAKER_01", "text": "好"},
                {"start": 10.6, "end": 11.2, "speaker": "SPEAKER_01", "text": "W"},
                {"start": 11.2, "end": 11.6, "speaker": "SPEAKER_01", "text": "26"},
                {"start": 16.0, "end": 16.5, "speaker": "SPEAKER_01", "text": "後"},
            ],
        }
        sliced_cohere = load_turns_from_benchmark_json(cohere_data, window_start=10.0, window_end=15.0)
        self.assertEqual(len(sliced_cohere), 1)
        self.assertEqual(sliced_cohere[0]["text"], "好W 26")
        self.assertAlmostEqual(sliced_cohere[0]["start"], 0.2, places=3)
        self.assertAlmostEqual(sliced_cohere[0]["end"], 1.6, places=3)

        vibe_data = {
            "backend": "vibevoice",
            "segments": [
                {"start": 1.0, "end": 3.0, "speaker": None, "text": "[Silence]"},
                {"start": 10.5, "end": 13.0, "speaker": "0", "text": "測試"},
            ],
        }
        sliced_vibe = load_turns_from_benchmark_json(vibe_data, window_start=10.0, window_end=15.0)
        self.assertEqual(sliced_vibe, [{"start": 0.5, "end": 3.0, "speaker": "0", "text": "測試"}])

    def test_group_words_splits_on_long_pause(self):
        cohere_data = {
            "backend": "cohere-2b-senko",
            "segments": [
                {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_01", "text": "前段"},
                {"start": 5.0, "end": 6.0, "speaker": "SPEAKER_01", "text": "靜音後"},
            ],
        }
        turns = load_turns_from_benchmark_json(cohere_data, window_start=0.0, window_end=8.0)
        self.assertEqual(
            [(t["start"], t["end"], t["text"]) for t in turns],
            [(1.0, 2.0, "前段"), (5.0, 6.0, "靜音後")],
        )

    def test_hybrid_with_segments_slices_at_word_level(self):
        hybrid_data = {
            "backend": "hybrid-cohere-vibevoice",
            "turns": [{"start": 10.0, "end": 14.0, "speaker": "SPEAKER_01", "text": "問有沒有W I", "source": "cohere"}],
            "segments": [
                {"start": 10.0, "end": 10.8, "speaker": "SPEAKER_01", "text": "問有沒有", "source": "cohere"},
                {"start": 12.2, "end": 13.0, "speaker": "SPEAKER_01", "text": "W", "source": "cohere"},
                {"start": 13.1, "end": 14.0, "speaker": "SPEAKER_01", "text": "I", "source": "cohere"},
            ],
        }
        turns = load_turns_from_benchmark_json(hybrid_data, window_start=10.0, window_end=12.0)
        self.assertEqual([(t["start"], t["end"], t["text"]) for t in turns], [(0.0, 0.8, "問有沒有")])

    def test_find_boundary_straddling_turns(self):
        data = {
            "backend": "vibevoice",
            "segments": [
                {"start": 5.0, "end": 12.0, "speaker": "0", "text": "跨起點"},
                {"start": 13.0, "end": 18.0, "speaker": "1", "text": "完整句"},
                {"start": 19.0, "end": 23.0, "speaker": "0", "text": "跨終點"},
            ],
        }
        found = find_boundary_straddling_turns(data, window_start=10.0, window_end=20.0)
        self.assertEqual([item["boundary"] for item in found], ["start", "end"])
        self.assertEqual(find_boundary_straddling_turns(data, window_start=0.0, window_end=30.0), [])

    def test_slice_mixed_segments_ignores_none_timestamps(self):
        data = {
            "backend": "cohere-2b-senko",
            "segments": [
                {"start": None, "end": 1.0, "speaker": "SPEAKER_01", "text": "壞起點"},
                {"start": 1.0, "end": None, "speaker": "SPEAKER_01", "text": "壞終點"},
                {"start": 1.5, "end": 2.5, "speaker": "SPEAKER_01", "text": "正常"},
            ],
        }
        turns = load_turns_from_benchmark_json(data, window_start=0.0, window_end=5.0)
        self.assertEqual([(t["start"], t["end"], t["text"]) for t in turns], [(1.5, 2.5, "正常")])

    def test_load_diarization_turns_uses_interval_intersection(self):
        vibe_data = {
            "backend": "vibevoice",
            "segments": [{"start": 1.0, "end": 9.0, "speaker": "0", "text": "跨界長句"}],
        }
        # Midpoint (5.0) is outside [7.0, 10.0], so text midpoint slicing omits it,
        # whereas diarization slicing keeps the exact 2.0s [0.0, 2.0] overlap.
        text_turns = load_turns_from_benchmark_json(vibe_data, window_start=7.0, window_end=10.0)
        diar_turns = load_diarization_turns_from_benchmark_json(vibe_data, window_start=7.0, window_end=10.0)
        self.assertEqual(text_turns, [])
        self.assertEqual([(t["start"], t["end"], t["speaker"]) for t in diar_turns], [(0.0, 2.0, "0")])
        der_res = compute_der([{"start": 0.0, "end": 2.0, "speaker": "A"}], diar_turns, collar=0.0)
        self.assertEqual(der_res["der"], 0.0)

    def test_score_cli_validates_window_and_collar_and_scores_json(self):
        repo_root = Path(__file__).resolve().parent.parent
        score_script = repo_root / "scripts" / "score.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            gt_path = tmp / "gt.json"
            pred_path = tmp / "pred.json"
            out_path = tmp / "report.json"
            gt_path.write_text(
                json.dumps({"turns": [{"start": 0.0, "end": 1.0, "speaker": "A", "text": "你好"}]}),
                encoding="utf-8",
            )
            pred_path.write_text(
                json.dumps({"backend": "vibevoice", "turns": [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": "你好"}]}),
                encoding="utf-8",
            )

            bad_win = subprocess.run(
                [sys.executable, str(score_script), str(gt_path), str(pred_path), "--window-start", "10", "--window-end", "5"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_win.returncode, 0)
            self.assertIn("--window-start must be < --window-end", bad_win.stderr)

            bad_collar = subprocess.run(
                [sys.executable, str(score_script), str(gt_path), str(pred_path), "--collar", "-0.1"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_collar.returncode, 0)
            self.assertIn("--collar must be >= 0", bad_collar.stderr)

            ok = subprocess.run(
                [sys.executable, str(score_script), str(gt_path), str(pred_path), "--out", str(out_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok.returncode, 0, msg=ok.stderr)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["results"][0]["cer"]["cer"], 0.0)
            self.assertEqual(report["results"][0]["der_collar"]["der"], 0.0)

    def _extract_seed_data(self, html_path: Path) -> dict:
        html_text = html_path.read_text(encoding="utf-8")
        m = re.search(r'<script id="seed-data" type="application/json">(.*?)</script>', html_text, re.DOTALL)
        self.assertIsNotNone(m)
        return json.loads(m.group(1))

    def test_build_gt_reviewer_playback_offset_and_stop_position_helpers(self):
        self.assertEqual(compute_playback_offset(None, audio_is_cropped=False), 0.0)
        self.assertEqual(compute_playback_offset(0.0, audio_is_cropped=False), 0.0)
        self.assertEqual(compute_playback_offset(60.0, audio_is_cropped=False), 60.0)
        self.assertEqual(compute_playback_offset(60.0, audio_is_cropped=True), 0.0)

        self.assertEqual(compute_playback_range(5.0, 6.0, 60.0), (65.0, 66.0))
        self.assertEqual(compute_playback_range(5.0, 6.0, 0.0), (5.0, 6.0))

        draft_full, html_full = build_reviewer_payload(
            "full.wav",
            [{"start": 5.0, "end": 6.0, "speaker": "SPEAKER_01", "text": "測試"}],
            window_start=60.0,
            window_end=135.0,
            audio_is_cropped=False,
        )
        self.assertNotIn("playback_offset", draft_full)
        self.assertEqual(draft_full["turns"][0]["start"], 5.0)
        self.assertEqual(html_full["playback_offset"], 60.0)
        self.assertFalse(html_full["audio_is_cropped"])

    def test_build_gt_reviewer_full_audio_nonzero_window_playback_and_scoring(self):
        repo_root = Path(__file__).resolve().parent.parent
        builder_script = repo_root / "scripts" / "build_gt_reviewer.py"
        score_script = repo_root / "scripts" / "score.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            audio_path = tmp / "full_recording.wav"
            audio_path.write_bytes(b"RIFF")
            seed_path = tmp / "seed.json"
            out_html = tmp / "review.html"
            out_draft = tmp / "gt_draft.json"
            out_score = tmp / "score.json"

            seed_path.write_text(
                json.dumps(
                    {
                        "backend": "vibevoice",
                        "turns": [{"start": 65.0, "end": 66.0, "speaker": "SPEAKER_00", "text": "這裡測試"}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            res = subprocess.run(
                [
                    sys.executable,
                    str(builder_script),
                    "--audio",
                    str(audio_path),
                    "--seed",
                    str(seed_path),
                    "--out-html",
                    str(out_html),
                    "--out-draft",
                    str(out_draft),
                    "--window-start",
                    "60",
                    "--window-end",
                    "135",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            draft = json.loads(out_draft.read_text(encoding="utf-8"))
            self.assertEqual([(t["start"], t["end"]) for t in draft["turns"]], [(5.0, 6.0)])
            self.assertNotIn("playback_offset", draft)

            html_state = self._extract_seed_data(out_html)
            self.assertEqual(html_state["playback_offset"], 60.0)
            self.assertFalse(html_state["audio_is_cropped"])
            self.assertEqual(
                compute_playback_range(
                    html_state["turns"][0]["start"],
                    html_state["turns"][0]["end"],
                    html_state["playback_offset"],
                ),
                (65.0, 66.0),
            )
            html_text = out_html.read_text(encoding="utf-8")
            self.assertIn("playbackOffset + Number(turn.start)", html_text)
            self.assertIn("playbackOffset + Number(turn.end)", html_text)
            self.assertIn("if (stopAt !== null && player.currentTime >= stopAt)", html_text)

            sc = subprocess.run(
                [
                    sys.executable,
                    str(score_script),
                    str(out_draft),
                    str(seed_path),
                    "--window-start",
                    "60",
                    "--window-end",
                    "135",
                    "--out",
                    str(out_score),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sc.returncode, 0, msg=sc.stderr)
            report = json.loads(out_score.read_text(encoding="utf-8"))
            self.assertEqual(report["results"][0]["cer"]["cer"], 0.0)
            self.assertEqual(report["results"][0]["cpcer"]["cpcer"], 0.0)
            self.assertEqual(report["results"][0]["der_collar"]["der"], 0.0)
            self.assertEqual(report["results"][0]["der_strict"]["der"], 0.0)

    def test_build_gt_reviewer_cropped_audio_nonzero_window_playback_and_scoring(self):
        repo_root = Path(__file__).resolve().parent.parent
        builder_script = repo_root / "scripts" / "build_gt_reviewer.py"
        score_script = repo_root / "scripts" / "score.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            audio_path = tmp / "cropped_window.wav"
            audio_path.write_bytes(b"RIFF")
            seed_path = tmp / "seed.json"
            out_html = tmp / "review.html"
            out_draft = tmp / "gt_draft.json"
            out_score = tmp / "score.json"

            seed_path.write_text(
                json.dumps(
                    {
                        "backend": "vibevoice",
                        "turns": [{"start": 65.0, "end": 66.0, "speaker": "SPEAKER_00", "text": "預裁片段"}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            res = subprocess.run(
                [
                    sys.executable,
                    str(builder_script),
                    "--audio",
                    str(audio_path),
                    "--seed",
                    str(seed_path),
                    "--out-html",
                    str(out_html),
                    "--out-draft",
                    str(out_draft),
                    "--window-start",
                    "60",
                    "--window-end",
                    "135",
                    "--audio-is-cropped",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            draft = json.loads(out_draft.read_text(encoding="utf-8"))
            self.assertEqual([(t["start"], t["end"]) for t in draft["turns"]], [(5.0, 6.0)])
            html_state = self._extract_seed_data(out_html)
            self.assertEqual(html_state["playback_offset"], 0.0)
            self.assertTrue(html_state["audio_is_cropped"])
            self.assertEqual(
                compute_playback_range(
                    html_state["turns"][0]["start"],
                    html_state["turns"][0]["end"],
                    html_state["playback_offset"],
                ),
                (5.0, 6.0),
            )

            sc = subprocess.run(
                [
                    sys.executable,
                    str(score_script),
                    str(out_draft),
                    str(seed_path),
                    "--window-start",
                    "60",
                    "--window-end",
                    "135",
                    "--out",
                    str(out_score),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sc.returncode, 0, msg=sc.stderr)
            report = json.loads(out_score.read_text(encoding="utf-8"))
            self.assertEqual(report["results"][0]["cer"]["cer"], 0.0)
            self.assertEqual(report["results"][0]["der_strict"]["der"], 0.0)

    def test_build_gt_reviewer_zero_window_start_and_invalid_window(self):
        repo_root = Path(__file__).resolve().parent.parent
        builder_script = repo_root / "scripts" / "build_gt_reviewer.py"
        score_script = repo_root / "scripts" / "score.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            audio_path = tmp / "overlap.wav"
            audio_path.write_bytes(b"RIFF")
            seed_path = tmp / "seed.json"
            out_html = tmp / "review.html"
            out_draft = tmp / "gt_draft.json"
            out_score = tmp / "score.json"

            seed_path.write_text(
                json.dumps(
                    {
                        "backend": "vibevoice",
                        "turns": [{"start": 5.0, "end": 6.0, "speaker": "SPEAKER_00", "text": "零起點"}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            res = subprocess.run(
                [
                    sys.executable,
                    str(builder_script),
                    "--audio",
                    str(audio_path),
                    "--seed",
                    str(seed_path),
                    "--out-html",
                    str(out_html),
                    "--out-draft",
                    str(out_draft),
                    "--window-start",
                    "0",
                    "--window-end",
                    "37",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            html_state = self._extract_seed_data(out_html)
            self.assertEqual(html_state["playback_offset"], 0.0)
            self.assertEqual(
                compute_playback_range(
                    html_state["turns"][0]["start"],
                    html_state["turns"][0]["end"],
                    html_state["playback_offset"],
                ),
                (5.0, 6.0),
            )
            sc = subprocess.run(
                [
                    sys.executable,
                    str(score_script),
                    str(out_draft),
                    str(seed_path),
                    "--window-start",
                    "0",
                    "--window-end",
                    "37",
                    "--out",
                    str(out_score),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sc.returncode, 0, msg=sc.stderr)
            report = json.loads(out_score.read_text(encoding="utf-8"))
            self.assertEqual(report["results"][0]["cer"]["cer"], 0.0)

            bad = subprocess.run(
                [
                    sys.executable,
                    str(builder_script),
                    "--audio",
                    str(audio_path),
                    "--seed",
                    str(seed_path),
                    "--out-html",
                    str(out_html),
                    "--window-start",
                    "100",
                    "--window-end",
                    "50",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("--window-start must be < --window-end", bad.stderr)

    def test_cuda_and_vllm_backends_use_word_level_window_slicing(self):
        for backend in ("cohere-2b-cuda-senko", "cohere-nano-cuda-senko", "cohere-2b-vllm-senko"):
            data = {
                "backend": backend,
                "turns": [{"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00", "text": "前詞後詞"}],
                "segments": [
                    {"start": 0.5, "end": 1.5, "speaker": "SPEAKER_00", "text": "前詞", "source": "cohere"},
                    {"start": 6.0, "end": 7.0, "speaker": "SPEAKER_00", "text": "後詞", "source": "cohere"},
                ],
            }
            self.assertEqual(
                find_boundary_straddling_turns(data, window_start=4.0, window_end=8.0),
                [],
            )
            sliced = load_turns_from_benchmark_json(data, window_start=4.0, window_end=8.0)
            self.assertEqual([(t["start"], t["end"], t["text"]) for t in sliced], [(2.0, 3.0, "後詞")])


if __name__ == "__main__":
    unittest.main()
