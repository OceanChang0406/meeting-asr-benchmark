"""Offline tests for the edit-path attribution diagnostic. All text below is synthetic."""

import contextlib
import io
import json
import random
import subprocess
import sys
import time
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import attribute_errors
from src.asr.cohere_guard import cohere_chunk_boundaries
from src.eval.attribution import (
    DEL,
    EQUAL,
    INS,
    SUB,
    EditOp,
    TimedEdit,
    attribute_by_regions,
    char_time_ranges,
    count_edit_ops,
    join_tokens_with_owner,
    levenshtein_alignment,
    normalize_with_source_map,
    timed_edits,
    verify_against_scorer,
)
from src.eval.metrics import _turns_to_full_text, compute_cer, levenshtein_counts, normalize_eval_text

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "attribute_errors.py"
ALPHABETS = ("ab", "abc", "abcd", "安好了嗎我們", "ab安好_", "x")


def reference_distance(ref: str, hyp: str) -> int:
    """Plain textbook Levenshtein distance, independent of the module under test."""
    previous = list(range(len(hyp) + 1))
    for i, ref_char in enumerate(ref, start=1):
        current = [i]
        for j, hyp_char in enumerate(hyp, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_char != hyp_char)))
        previous = current
    return previous[-1]


class TestLevenshteinAlignment(unittest.TestCase):
    def test_replays_a_valid_optimal_path(self):
        rng = random.Random(20251214)
        for _ in range(3000):
            alphabet = rng.choice(ALPHABETS)
            ref = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 15)))
            hyp = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 15)))
            with self.subTest(ref=ref, hyp=hyp):
                ops = levenshtein_alignment(ref, hyp)
                counts = count_edit_ops(ops)
                self.assertEqual(counts["edits"], reference_distance(ref, hyp))
                self.assertEqual("".join(ref[i] for op, i, _ in ops if op in (EQUAL, SUB, DEL)), ref)
                self.assertEqual("".join(hyp[j] for op, _, j in ops if op in (EQUAL, SUB, INS)), hyp)
                for op, i, j in ops:
                    if op in (EQUAL, SUB):
                        self.assertEqual((op == EQUAL), ref[i] == hyp[j])

    def test_operation_mix_equals_the_official_scorer(self):
        rng = random.Random(7)
        for _ in range(5000):
            alphabet = rng.choice(ALPHABETS)
            ref = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 16)))
            hyp = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 16)))
            official = levenshtein_counts(ref, hyp)
            replayed = count_edit_ops(levenshtein_alignment(ref, hyp))
            with self.subTest(ref=ref, hyp=hyp):
                for key in ("edits", "substitutions", "deletions", "insertions", "ref_len", "hyp_len"):
                    self.assertEqual(replayed[key], official[key], key)

    def test_tie_order_is_substitution_then_deletion_then_insertion(self):
        self.assertEqual(count_edit_ops(levenshtein_alignment("ab", "ba")), {"edits": 2, "substitutions": 2, "deletions": 0, "insertions": 0, "ref_len": 2, "hyp_len": 2})
        self.assertEqual([op for op, _, _ in levenshtein_alignment("", "ab")], [INS, INS])
        self.assertEqual([op for op, _, _ in levenshtein_alignment("ab", "")], [DEL, DEL])
        self.assertEqual([op for op, _, _ in levenshtein_alignment("ab", "ab")], [EQUAL, EQUAL])
        self.assertEqual(levenshtein_alignment("", ""), [])

    def test_large_inputs_stay_exact_and_fast(self):
        rng = random.Random(3)
        alphabet = "安好了嗎我們大家"
        # 2,000 x 2,000 random characters against the official scorer, whose own pass is pure Python.
        ref = "".join(rng.choice(alphabet) for _ in range(2000))
        hyp = "".join(rng.choice(alphabet) for _ in range(2000))
        official, replayed = levenshtein_counts(ref, hyp), count_edit_ops(levenshtein_alignment(ref, hyp))
        for key in ("edits", "substitutions", "deletions", "insertions", "ref_len", "hyp_len"):
            self.assertEqual(replayed[key], official[key], key)
        # The full published size (16,042 reference characters) with a distance known by construction:
        # scattered substitutions of a random string are paid by exactly that many substitutions.
        ref = "".join(rng.choice(alphabet) for _ in range(16042))
        chars = list(ref)
        for position in rng.sample(range(len(chars)), 300):
            chars[position] = rng.choice(alphabet.replace(chars[position], ""))
        started = time.perf_counter()
        counts = count_edit_ops(levenshtein_alignment(ref, "".join(chars)))
        self.assertLess(time.perf_counter() - started, 30.0)
        self.assertEqual(counts, {"edits": 300, "substitutions": 300, "deletions": 0, "insertions": 0, "ref_len": 16042, "hyp_len": 16042})


class TestSourceMaps(unittest.TestCase):
    def test_normalize_with_source_map_matches_the_scorer(self):
        rng = random.Random(11)
        pool = "AbZ 0９_-,．！[Silence]【】嗎\u3000\t"
        for _ in range(2000):
            text = "".join(rng.choice(pool) for _ in range(rng.randrange(0, 24)))
            normalized, source = normalize_with_source_map(text)
            with self.subTest(text=text):
                self.assertEqual(normalized, normalize_eval_text(text))
                self.assertEqual(len(normalized), len(source))
                self.assertEqual(normalized, "".join(text[index].lower() for index in source))
        self.assertEqual(normalize_with_source_map("Ａ[Silence]b!"), (normalize_eval_text("Ａ[Silence]b!"), [0, 10]))

    def test_join_tokens_tracks_the_owner_of_every_character(self):
        self.assertEqual(join_tokens_with_owner(["ab ", "", "cd", "安", "ef"]), ("ab cd安ef", [0, 0, -1, 2, 2, 3, 4, 4]))
        self.assertEqual(join_tokens_with_owner([]), ("", []))


class TestTimedEdits(unittest.TestCase):
    def test_word_timestamps_are_used_only_when_they_reproduce_the_text(self):
        turns = [{"start": 0.0, "end": 2.0, "text": "ab", "speaker": "A"}, {"start": 3.0, "end": 5.0, "text": "cd", "speaker": "B"}]
        words = [{"text": "cd", "start": 3.1, "end": 3.9}, {"text": "ab", "start": 0.1, "end": 0.9}]
        self.assertEqual(_turns_to_full_text(turns), "ab cd")
        self.assertEqual(char_time_ranges(turns, words), [(0.1, 0.9), (0.1, 0.9), (0.9, 3.1), (3.1, 3.9), (3.1, 3.9)])
        self.assertEqual(char_time_ranges(turns), [(0.0, 2.0), (0.0, 2.0), (2.0, 3.0), (3.0, 5.0), (3.0, 5.0)])
        self.assertEqual(char_time_ranges(turns, words[:1]), char_time_ranges(turns), "mismatching words fall back to turn times")
        non_speech = [{"start": 0.0, "end": 1.0, "text": "[Silence]", "speaker": None}]
        self.assertEqual(char_time_ranges(non_speech), [])

        self.assertEqual(char_time_ranges([{"start": 0.0, "end": 1.0, "text": "ab", "speaker": None}]), [(0.0, 1.0), (0.0, 1.0)])
        self.assertEqual(char_time_ranges([{"start": 0.0, "end": 0.0, "text": "ab", "speaker": "A"}]), [(0.0, 0.0)] * 2)

    def test_substitutions_sit_on_hypothesis_speech_and_deletions_on_reference_speech(self):
        ref = [{"start": 0.0, "end": 4.0, "text": "安好嗎", "speaker": "A"}]
        hyp = [{"start": 10.0, "end": 13.0, "text": "安你好", "speaker": "A"}]
        edits = timed_edits(ref, hyp)
        self.assertEqual(count_edit_ops([EditOp(SUB, 0, 0)] * 0 + [EditOp(edit.op, 0, 0) for edit in edits])["edits"], 2)
        self.assertEqual([(edit.op, edit.ref_time, edit.hyp_time, edit.time) for edit in edits], [(SUB, 2.0, 11.5, 11.5), (SUB, 2.0, 11.5, 11.5)])

        spoken = "安你好嗎"  # one inserted character: the optimal path is unique
        inserted = timed_edits(
            ref,
            [{"start": 0.0, "end": 2.5, "text": spoken, "speaker": "A"}],
            [{"text": char, "start": 0.5 * index, "end": 0.5 * index + 0.4} for index, char in enumerate(spoken)],
        )
        self.assertEqual([(edit.op, edit.ref_time, edit.hyp_time, edit.time) for edit in inserted], [(INS, None, 0.7, 0.7)])
        deleted = timed_edits([{"start": 0.0, "end": 3.0, "text": "安好嗎", "speaker": "A"}], [{"start": 0.0, "end": 2.0, "text": "安嗎", "speaker": "A"}])
        self.assertEqual([(edit.op, edit.hyp_time, edit.time) for edit in deleted], [(DEL, None, 1.5)])  # turn times without word timestamps

    def test_operations_are_counted_per_half_open_region_and_unplaced_ones_reported(self):
        edits = [TimedEdit(SUB, 1.0, 1.0), TimedEdit(INS, None, 5.0), TimedEdit(DEL, 12.0, None), TimedEdit(DEL, None, None), TimedEdit(SUB, 0.0, 0.0)]
        self.assertEqual(
            attribute_by_regions(edits, [(0.0, 5.0), (5.0, 10.0), (10.0, 20.0)]),
            [{"sub": 2, "del": 0, "ins": 0}, {"sub": 0, "del": 0, "ins": 1}, {"sub": 0, "del": 1, "ins": 0}, {"sub": 0, "del": 1, "ins": 0}],
        )
        self.assertEqual(attribute_by_regions([], [(0.0, 1.0)]), [{"sub": 0, "del": 0, "ins": 0}] * 2)

    def test_verify_refuses_a_path_that_disagrees_with_the_scorer(self):
        self.assertEqual(verify_against_scorer("安好嗎", "安你好"), {"edits": 2, "substitutions": 2, "deletions": 0, "insertions": 0, "ref_len": 3, "hyp_len": 3})
        with patch("src.eval.attribution.levenshtein_alignment", return_value=[EditOp(EQUAL, 0, 0), EditOp(EQUAL, 1, 1), EditOp(EQUAL, 2, 2)]):
            with self.assertRaises(AssertionError):
                verify_against_scorer("安好嗎", "安你好")


class TestAttributeErrorsCli(unittest.TestCase):
    def test_empty_reference_window_and_final_endpoint(self):
        from scripts.attribute_errors import attribute_prediction

        pred = {
            "turns": [dict(start=1, end=2, text="甲", speaker="A")],
            "segments": [dict(start=2, end=2, text="甲")],
        }
        report = attribute_prediction({"turns": []}, pred, window=(1, 9), bin_seconds=1, audio=None)
        self.assertEqual(report["audio_seconds"], 2)
        self.assertEqual(report["window"]["end"], 2)
        self.assertEqual(report["window"]["inside"]["edits"], 1)
        self.assertEqual(sum(item["edits"] for item in report["window"]["outside"]), 0)
        self.assertEqual([item["edits"] for item in report["bins"]], [0, 1])
        empty = attribute_prediction({"turns": []}, {"turns": []}, window=None, bin_seconds=1, audio=None)
        self.assertEqual(empty["audio_seconds"], 0)

    GT = [
        {"start": 0.0, "end": 4.0, "speaker": "A", "text": "今天天氣如何"},
        {"start": 4.5, "end": 9.0, "speaker": "B", "text": "明天會下雨"},
        {"start": 9.5, "end": 14.0, "speaker": "A", "text": "記得帶傘出門"},
    ]
    PREDICTION = {
        "backend": "cohere-2b-senko",
        "audio_seconds": 14.0,
        "text": "今天天氣如何明天會夏雨記得帶傘出門出門",
        "turns": [
            {"start": 0.0, "end": 4.0, "speaker": "A", "text": "今天天氣如何"},
            {"start": 4.5, "end": 9.0, "speaker": "B", "text": "明天會夏雨"},
            {"start": 9.5, "end": 14.0, "speaker": "A", "text": "記得帶傘出門出門"},
        ],
        "segments": [
            {
                "start": 9.5,
                "end": 14.0,
                "text": "記得帶傘出門出門",
                "words": [{"text": char, "start": 9.5 + 0.75 * index, "end": 9.5 + 0.75 * index + 0.5} for index, char in enumerate("記得帶傘出門出門")],
            }
        ],
    }

    def _write(self, tmpdir, name, payload):
        path = Path(tmpdir) / name
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_report_matches_the_scorer_and_covers_the_whole_timeline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            gt = self._write(tmpdir, "gt.json", self.GT)
            pred = self._write(tmpdir, "pred.json", self.PREDICTION)
            out = Path(tmpdir) / "report.json"
            proc = subprocess.run([sys.executable, str(SCRIPT), str(gt), str(pred), "--bin-seconds", "5", "--window", "9", "14", "--out", str(out)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("edit path verified against the scorer", proc.stdout)
            self.assertNotIn("記得帶傘", proc.stdout, "the printed report holds counts only")
            report = json.loads(out.read_text(encoding="utf-8"))["results"][0]
        self.assertTrue(report["edit_path_verified"])
        self.assertEqual((report["official_cer"]["edits"], report["official_cer"]["substitutions"], report["official_cer"]["insertions"]), (3, 1, 2))
        self.assertEqual(report["errors_outside_timeline_or_unplaced"], 0)
        self.assertEqual((len(report["bins"]), report["bins"][0]["start"], report["bins"][-1]["end"]), (3, 0.0, 14.0))
        self.assertEqual(sum(row["edits"] for row in report["bins"]), 3)
        self.assertEqual(report["window"]["inside"]["ins"], 2)
        self.assertEqual([row["sub"] for row in report["window"]["outside"]], [1, 0])
        self.assertEqual((report["bins"][0]["overlap_ratio"], report["bins"][0]["speech_ratio"]), (0.0, 0.9))
        self.assertEqual(report["bins"][2]["same_char_run"], 1)
        self.assertEqual(report["bins"][2]["phrase_repeat"], 2)
        # R1-04: the whole-file row comes from the scorer and the full text; without audio the chunk count is unknown.
        whole = report["whole_file"]
        self.assertEqual({key: whole[key] for key in ("ref_chars", "edits", "sub", "del", "ins", "same_char_run", "phrase_repeat", "overlap_ratio", "chunks", "chunk_starts")}, {"ref_chars": 17, "edits": 3, "sub": 1, "del": 0, "ins": 2, "same_char_run": 2, "phrase_repeat": 2, "overlap_ratio": 0.0, "chunks": None, "chunk_starts": None})
        self.assertEqual(whole["cer"], report["official_cer"]["cer"])
        # The printed row and the JSON row agree.
        line = next(line for line in proc.stdout.splitlines() if line.startswith("| whole file |"))
        self.assertEqual([cell.strip() for cell in line.strip("|").split("|")][1:], ["17", "3", "1", "0", "2", f"{whole['cer']:.2%}", "2", "2", "0.00%", "unknown"])

    @staticmethod
    def _wav(path: Path, seconds: float) -> Path:
        """A synthetic 16 kHz mono 16-bit WAV of constant amplitude."""
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(np.full(int(seconds * 16000), 8192, dtype="<i2").tobytes())
        return path

    def test_whole_file_summary_is_computed_over_the_full_timeline(self):
        # R1-04: a phrase repeated across bin edges shows fewer repeats in every bin, and the GT overlap
        # is real; the whole-file row must show both whatever the bin width is.
        filler = lambda start, count: "".join(chr(0x4E00 + start + index) for index in range(count))  # noqa: E731  distinct characters
        body = filler(0, 39) + "戊己" * 5 + filler(100, 31)  # 80 characters placed one per second
        gt = [
            {"start": 0.0, "end": 45.0, "speaker": "A", "text": body[:45]},
            {"start": 40.0, "end": 60.0, "speaker": "B", "text": body[45:65]},
            {"start": 60.0, "end": 80.0, "speaker": "A", "text": body[65:]},
        ]  # A and B overlap from 40 s to 45 s
        pred = {
            "backend": "cohere-2b-senko",
            "audio_seconds": 80.0,
            "turns": [{"start": 0.0, "end": 80.0, "speaker": "A", "text": body}],
            "segments": [{"start": float(index), "end": float(index) + 0.9, "speaker": "A", "text": char} for index, char in enumerate(body)],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            audio = self._wav(Path(tmpdir) / "synthetic.wav", 80.0)
            gt_path, pred_path = self._write(tmpdir, "gt.json", gt), self._write(tmpdir, "pred.json", pred)
            out = Path(tmpdir) / "report.json"
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), str(gt_path), str(pred_path), "--bin-seconds", "40", "--audio", str(audio), "--out", str(out)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            cli_report = json.loads(out.read_text(encoding="utf-8"))["results"][0]
            expected_chunks = len(cohere_chunk_boundaries(np.full(80 * 16000, 0.25, dtype=np.float32), 16000))
            whole_rows = {}
            for width in (5.0, 15.0, 40.0):
                report = attribute_errors.attribute_prediction(gt, pred, window=None, bin_seconds=width, audio=audio)
                self.assertEqual([row["chunks"] for row in report["bins"]], [len(row["chunk_starts"]) for row in report["bins"]])
                whole_rows[width] = report["whole_file"]
                self.assertEqual(max(row["phrase_repeat"] for row in report["bins"]) < 5, True, msg=width)
            without_audio = attribute_errors.attribute_prediction(gt, pred, window=None, bin_seconds=15.0, audio=None)
        self.assertEqual(whole_rows[5.0], whole_rows[15.0])
        self.assertEqual(whole_rows[15.0], whole_rows[40.0])
        self.assertEqual(whole_rows[40.0], cli_report["whole_file"])
        whole = whole_rows[40.0]
        self.assertEqual({key: whole[key] for key in ("phrase_repeat", "same_char_run", "overlap_ratio", "speech_ratio", "chunks", "edits", "cer")}, {"phrase_repeat": 5, "same_char_run": 1, "overlap_ratio": 0.0625, "speech_ratio": 1.0, "chunks": expected_chunks, "edits": 0, "cer": 0.0})
        self.assertEqual(whole["chunk_starts"], sorted(whole["chunk_starts"]))
        self.assertEqual((without_audio["whole_file"]["chunks"], without_audio["whole_file"]["chunk_starts"], without_audio["chunk_boundaries_estimated"]), (None, None, False))
        self.assertEqual(without_audio["whole_file"]["phrase_repeat"], 5)
        line = next(line for line in proc.stdout.splitlines() if line.startswith("| whole file |"))
        self.assertEqual([cell.strip() for cell in line.strip("|").split("|")][1:], ["80", "0", "0", "0", "0", "0.00%", "1", "5", "6.25%", str(expected_chunks)])

    def test_edit_path_mismatch_refuses_to_attribute(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            gt = self._write(tmpdir, "gt.json", self.GT)
            pred = self._write(tmpdir, "pred.json", self.PREDICTION)
            with patch("scripts.attribute_errors.levenshtein_alignment", return_value=[]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    attribute_errors.attribute_prediction(json.loads(gt.read_text(encoding="utf-8")), json.loads(pred.read_text(encoding="utf-8")), window=None, bin_seconds=15.0, audio=None)

    def test_argument_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            gt = self._write(tmpdir, "gt.json", self.GT)
            pred = self._write(tmpdir, "pred.json", self.PREDICTION)
            for argv in (["--window", "5", "2"], ["--window", "-1", "2"], ["--bin-seconds", "0"]):
                with self.subTest(argv=argv):
                    proc = subprocess.run([sys.executable, str(SCRIPT), str(gt), str(pred), *argv], capture_output=True, text=True, check=False)
                    self.assertEqual(proc.returncode, 2)

    def test_turn_only_predictions_and_multiple_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            gt = self._write(tmpdir, "gt.json", self.GT)
            first = self._write(tmpdir, "a.json", self.PREDICTION)
            second = self._write(tmpdir, "b.json", {"backend": "vibevoice", "audio_seconds": 14.0, "turns": self.GT})
            out = Path(tmpdir) / "report.json"
            proc = subprocess.run([sys.executable, str(SCRIPT), str(gt), str(first), str(second), "--out", str(out)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            results = json.loads(out.read_text(encoding="utf-8"))["results"]
        self.assertEqual([result["file"] for result in results], ["a.json", "b.json"])
        self.assertEqual(results[1]["official_cer"]["edits"], 0)
        self.assertIsNone(results[1]["asr_text_equals_aligned_words"])
        self.assertEqual(results[0]["asr_text_equals_aligned_words"], False)
        self.assertFalse(results[0]["chunk_boundaries_estimated"])
        self.assertEqual(compute_cer(_turns_to_full_text(self.GT), self.PREDICTION["text"])["edits"], 3)


if __name__ == "__main__":
    unittest.main()
