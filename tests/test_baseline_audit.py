"""Synthetic offline regression tests for baseline audit, Guard pairing, and speaker diagnostics."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.eval.baseline_audit import (
    aggregate_speaker_diagnostics,
    build_reuse_metadata,
    compare_manifests,
    compare_score_rows,
    compare_with_adjacent_score,
    count_unassigned_non_event_speech,
    diagnose_missed_speakers,
    evaluate_guard_batches,
    get_scorer_identity,
    inventory_predictions,
    list_prediction_json_files,
    merge_intervals,
    render_guard_markdown,
    render_rescore_markdown,
    render_speakers_markdown,
    rescore_baseline_batch,
    validate_safe_filename_component,
    verify_manifest_files,
)
from src.eval.metrics import compute_cer, compute_cpcer, compute_der

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_workspace(root: Path) -> dict[str, Path]:
    """Create a minimal synthetic manifest + WAV + GT workspace with valid SHA-256 hashes."""
    audio_dir = root / "data" / "public" / "aishell4" / "audio"
    gt_dir = root / "data" / "public" / "aishell4" / "gt"
    res_dir = root / "data" / "public" / "aishell4" / "results"
    audio_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    wav_path = audio_dir / "synth_short.wav"
    wav_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt synthetic-audio-bytes")

    gt_payload = {
        "slice_name": "synth_short",
        "audio_seconds": 20.0,
        "turns": [
            {"start": 0.0, "end": 10.0, "speaker": "REF_LONG", "text": "今天開會討論模型基準"},
            {"start": 11.0, "end": 11.8, "speaker": "REF_SHORT", "text": "好的"},
        ],
    }
    gt_path = gt_dir / "synth_short_gt.json"
    gt_path.write_text(json.dumps(gt_payload, ensure_ascii=False), encoding="utf-8")

    manifest_payload = {
        "dataset": "SYNTHETIC",
        "audio_format": "16 kHz mono 16-bit PCM WAV",
        "channel": 0,
        "slices": [
            {
                "slice_name": "synth_short",
                "purpose": "synthetic_test",
                "synthetic_concat": False,
                "session_ids": ["SYN_01"],
                "audio_seconds": 20.0,
                "speaker_count": 2,
                "overlap_seconds": 0.0,
                "overlap_ratio": 0.0,
                "wav_relpath": "data/public/aishell4/audio/synth_short.wav",
                "wav_sha256": _sha256_file(wav_path),
                "gt_relpath": "data/public/aishell4/gt/synth_short_gt.json",
                "gt_sha256": _sha256_file(gt_path),
            }
        ],
    }
    manifest_path = root / "data" / "public" / "aishell4" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "root": root,
        "manifest": manifest_path,
        "wav": wav_path,
        "gt": gt_path,
        "results": res_dir,
    }


def _make_pred_payload(
    *,
    backend: str = "cohere-2b-senko",
    audio_sha256: str | None = None,
    audio_seconds: float = 20.0,
    turns: list[dict] | None = None,
    diarization_raw: list[dict] | None = None,
    diarization_merged: list[dict] | None = None,
    guard_enabled: bool = False,
    senko_mer_cos: float = 0.81,
    include_provenance: bool = True,
    processing_seconds: float | None = 1.5,
    guard_telemetry: dict | None = None,
) -> dict:
    payload: dict = {
        "backend": backend,
        "audio_seconds": audio_seconds,
        "turns": turns if turns is not None else [],
    }
    if processing_seconds is not None:
        payload["processing_seconds"] = processing_seconds
    if diarization_raw is not None:
        payload["diarization_raw"] = diarization_raw
    if diarization_merged is not None:
        payload["diarization_merged"] = diarization_merged
    if include_provenance:
        eff: dict = {
            "backend": backend,
            "transcript_mode": "clean",
            "senko_mer_cos": senko_mer_cos,
            "allow_online": False,
        }
        if guard_enabled:
            eff["cohere_guard"] = True
            eff["cohere_guard_max_same_char"] = 10
        payload["provenance"] = {
            "git_commit": "a" * 40,
            "git_dirty": False,
            "audio_sha256": audio_sha256,
            "effective_config": eff,
            "config_sha256": "c" * 64,
            "model_revisions": {"synthetic-model-6bit": "b" * 40},
            "benchmark_timestamp_utc": "2026-01-01T00:00:00Z",
        }
    if guard_telemetry is not None:
        payload["cohere_guard"] = guard_telemetry
    return payload


class TestBaselineAudit(unittest.TestCase):
    def test_cli_preflights_reports_and_der_collar(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = _make_synthetic_workspace(root)
            out = root / "audit"
            cmd = [
                sys.executable, "-B", str(REPO_ROOT / "scripts/audit_m4_baseline.py"), "inventory",
                "--manifest", str(ws["manifest"]), "--data-root", str(root),
                "--results-dir", f"base={ws['results']}", "--out-dir", str(out),
            ]
            for value in ("nan", "inf"):
                with self.subTest(collar=value):
                    bad = cmd[:-1] + [str(root / value), "--collar", value]
                    proc = subprocess.run(bad, capture_output=True, text=True)
                    self.assertEqual(proc.returncode, 2)
                    self.assertIn("--collar must be finite", proc.stderr)
                    self.assertFalse((root / value).exists())

            out.mkdir()
            target = root / "original.json"
            target.write_text("untouched", encoding="utf-8")
            (out / "a01_inventory.json").symlink_to(target)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("--out-dir", proc.stderr)
            self.assertEqual(target.read_text(encoding="utf-8"), "untouched")
            self.assertFalse((out / "a01_inventory.md").exists())

    def test_unassigned_chars_in_cpcer_and_rescore_diff_explanation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = _make_synthetic_workspace(Path(tmpdir))
            wav_sha = _sha256_file(ws["wav"])
            # Include: 1) normal assigned turns, 2) unassigned non-event speech ("插話測試", 4 chars),
            # 3) unassigned non-speech event ("[Silence]", 0 chars).
            turns = [
                {"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準"},
                {"start": 11.0, "end": 11.8, "speaker": "S1", "text": "好的"},
                {"start": 12.0, "end": 13.0, "speaker": None, "text": "插話測試"},
                {"start": 13.5, "end": 14.0, "speaker": None, "text": "[Silence]"},
            ]
            pred_data = _make_pred_payload(audio_sha256=wav_sha, turns=turns)
            unassigned = count_unassigned_non_event_speech(pred_data)
            self.assertEqual(unassigned["unassigned_non_event_turns"], 1)
            self.assertEqual(unassigned["unassigned_non_event_chars"], 4)

            pred_path = ws["results"] / "synth_short_cohere_2b_senko.json"
            pred_path.write_text(json.dumps(pred_data, ensure_ascii=False), encoding="utf-8")

            # Simulate an older adjacent .score.json computed before unassigned-char cpCER penalty
            # (same CER/DER/speaker_mapping, but 0 edits / 12 hyp_chars instead of 4 edits / 16 hyp_chars).
            gt_data = json.loads(ws["gt"].read_text(encoding="utf-8"))
            assigned_only_turns = [t for t in turns if t["speaker"] is not None]
            old_cpcer = compute_cpcer(gt_data["turns"], assigned_only_turns)
            cer_res = compute_cer("今天開會討論模型基準好的", "今天開會討論模型基準好的插話測試")
            der_c = compute_der(gt_data["turns"], assigned_only_turns, collar=0.25)
            der_s = compute_der(gt_data["turns"], assigned_only_turns, collar=0.0)
            adj_score = {
                "gt": ws["gt"].name,
                "collar": 0.25,
                "results": [
                    {
                        "file": pred_path.name,
                        "backend": "cohere-2b-senko",
                        "ref_speakers": 2,
                        "hyp_speakers": 2,
                        "cer": cer_res,
                        "cpcer": old_cpcer,
                        "der_collar": der_c,
                        "der_strict": der_s,
                    }
                ],
            }
            pred_path.with_suffix(".score.json").write_text(
                json.dumps(adj_score, ensure_ascii=False), encoding="utf-8"
            )

            manifest = json.loads(ws["manifest"].read_text(encoding="utf-8"))
            ver = verify_manifest_files(manifest, ws["root"])
            self.assertTrue(ver["all_ok"])
            inv = inventory_predictions(list_prediction_json_files(ws["results"]), ver)
            self.assertEqual(inv["valid_count"], 1)

            out_scores = Path(tmpdir) / "scores"
            report = rescore_baseline_batch(inv, ver, ws["root"], out_scores, repo_root=REPO_ROOT)
            self.assertEqual(report["scored_count"], 1)
            row = report["rows"][0]
            self.assertEqual(row["text_source_label"], "最終稿文字")
            self.assertEqual(row["full_metrics"]["unassigned_non_event_chars"], 4)
            self.assertEqual(row["full_metrics"]["cpcer_edits"], 4)
            self.assertAlmostEqual(row["full_metrics"]["cpcer"], round(4 / 12, 6), places=6)

            diff = row["diff_vs_existing_score"]
            self.assertEqual(diff["status"], "cpcer_unassigned_char_insertion_penalty")
            self.assertEqual(diff["cpcer_edits_diff"], 4)
            self.assertEqual(diff["cpcer_hyp_chars_diff"], 4)
            self.assertFalse(diff["speaker_mapping_changed"])
            self.assertAlmostEqual(diff["cpcer_diff_ratio"], round(4 / 12, 6), places=6)
            self.assertAlmostEqual(diff["cpcer_diff_pp"], round((4 / 12) * 100.0, 4), places=4)

            md = render_rescore_markdown(report)
            self.assertIn("最終稿文字", md)
            self.assertIn("0.333333", md)
            self.assertIn("+33.3333 pp", md)

    def test_distinct_overlap_counts_by_stage(self):
        def turn(label, start, end):
            return {"speaker": label, "start": start, "end": end, "text": "x"}

        gt = {"turns": [turn("A", 0, 2), turn("B", 2, 2.4)]}
        pred = {
            "diarization_raw": [turn("Y", 0, 1), turn("X", 1, 2), turn("Z", 2, 2.4)],
            "diarization_merged": [turn("Z", 0, 2.4)],
            "turns": [turn("B", 0, 2), turn("A", 2, 2.4)],
        }
        report = diagnose_missed_speakers(gt, pred, slice_name="synthetic")
        stages = report["stages"]
        raw = stages["diarization_raw"]["overlap_counts"]
        self.assertEqual(raw["per_reference"], {"zero": 0, "one": 1, "multiple": 1})
        self.assertEqual(raw["per_prediction"]["one"], 3)
        self.assertEqual(stages["diarization_merged"]["overlap_counts"]["per_prediction"]["multiple"], 1)
        self.assertEqual(stages["final"]["overlap_counts"]["per_reference"]["one"], 2)
        md = render_speakers_markdown(aggregate_speaker_diagnostics([report]))
        self.assertIn("| `synthetic` | 0 / 1 / 1 | 0 / 3 / 0 |", md)

    def test_overlap_counts_empty_missing_and_simultaneous(self):
        gt = {"turns": [{"start": 0, "end": 1, "speaker": s, "text": "x"} for s in "AB"]}
        pred = {"turns": gt["turns"] * 2, "diarization_raw": []}
        stages = diagnose_missed_speakers(gt, pred, slice_name="simultaneous")["stages"]
        self.assertIsNone(stages["diarization_merged"]["overlap_counts"])
        empty = stages["diarization_raw"]["overlap_counts"]
        self.assertEqual(empty["per_reference"]["zero"], 2)
        self.assertEqual(sum(empty["per_prediction"].values()), 0)
        self.assertEqual(stages["final"]["overlap_counts"]["per_prediction"]["multiple"], 2)

    def test_ultra_short_speaker_covered_by_another_speaker_and_stage_independence(self):
        gt = {
            "turns": [
                {"start": 0.0, "end": 10.0, "speaker": "REF_LONG", "text": "長發言"},
                {"start": 11.0, "end": 11.8, "speaker": "REF_SHORT", "text": "嗯"},
            ]
        }
        # diarization_raw separates both speakers cleanly;
        # diarization_merged and final collapse REF_SHORT under P0 (which maps 1-to-1 to REF_LONG).
        pred = {
            "backend": "cohere-2b-senko",
            "diarization_raw": [
                {"start": 0.0, "end": 10.0, "speaker": "RAW_0"},
                {"start": 11.0, "end": 11.8, "speaker": "RAW_1"},
            ],
            "diarization_merged": [
                {"start": 0.0, "end": 10.0, "speaker": "P0"},
                {"start": 11.0, "end": 11.8, "speaker": "P0"},
            ],
            "turns": [
                {"start": 0.0, "end": 10.0, "speaker": "P0", "text": "長發言"},
                {"start": 11.0, "end": 11.8, "speaker": "P0", "text": "嗯"},
            ],
        }
        diag = diagnose_missed_speakers(gt, pred, slice_name="short_cover")
        self.assertEqual(diag["speaker_counts"]["gt"], 2)
        self.assertEqual(diag["speaker_counts"]["diarization_raw"], 2)
        self.assertEqual(diag["speaker_counts"]["diarization_merged"], 1)
        self.assertEqual(diag["speaker_counts"]["final"], 1)

        # In raw stage, <=1s speaker is both covered (1.0) and attributed (1.0).
        raw_short = diag["stages"]["diarization_raw"]["buckets"]["<=1s"]
        self.assertEqual(raw_short["speaker_count"], 1)
        self.assertEqual(raw_short["matched_speaker_count"], 1)
        self.assertEqual(raw_short["any_pred_coverage_rate"], 1.0)
        self.assertEqual(raw_short["attribution_accuracy_rate"], 1.0)

        # In merged & final stages, <=1s speaker is 100% covered by P0,
        # but 0% attributed because P0 is assigned to REF_LONG in whole-clip 1-to-1 matching!
        for stage in ("diarization_merged", "final"):
            b_short = diag["stages"][stage]["buckets"]["<=1s"]
            self.assertEqual(b_short["speaker_count"], 1)
            self.assertEqual(b_short["matched_speaker_count"], 0)
            self.assertAlmostEqual(b_short["ref_speech_seconds"], 0.8, places=6)
            self.assertEqual(b_short["any_pred_coverage_rate"], 1.0)
            self.assertEqual(b_short["attribution_accuracy_rate"], 0.0)

            b_long = diag["stages"][stage]["buckets"][">5s"]
            self.assertEqual(b_long["attribution_accuracy_rate"], 1.0)

            # Weighted aggregate: (10.0 + 0.0) / 10.8 for attribution, 10.8 / 10.8 for coverage.
            b_all = diag["stages"][stage]["buckets"]["all"]
            self.assertEqual(b_all["any_pred_coverage_rate"], 1.0)
            self.assertAlmostEqual(b_all["attribution_accuracy_rate"], round(10.0 / 10.8, 6), places=6)

        # No per-segment cherry-picking: splitting 1 GT speaker across 2 pred speakers only credits the best 1.
        gt_split = {
            "turns": [
                {"start": 0.0, "end": 4.0, "speaker": "A", "text": "前半"},
                {"start": 6.0, "end": 10.0, "speaker": "A", "text": "後半"},
            ]
        }
        pred_split = {
            "backend": "cohere-2b-senko",
            "turns": [
                {"start": 0.0, "end": 4.0, "speaker": "P0", "text": "前半"},
                {"start": 6.0, "end": 10.0, "speaker": "P1", "text": "後半"},
            ],
        }
        split_diag = diagnose_missed_speakers(gt_split, pred_split, slice_name="no_cherry_pick")
        # Missing diarization_raw / diarization_merged must NOT be fabricated.
        self.assertFalse(split_diag["stages"]["diarization_raw"]["available"])
        self.assertIsNone(split_diag["speaker_counts"]["diarization_raw"])
        self.assertFalse(split_diag["stages"]["diarization_merged"]["available"])
        self.assertIsNone(split_diag["speaker_counts"]["diarization_merged"])
        final_all = split_diag["stages"]["final"]["buckets"]["all"]
        self.assertEqual(final_all["any_pred_coverage_rate"], 1.0)
        self.assertEqual(final_all["attribution_accuracy_rate"], 0.5)

    def test_same_speaker_overlapping_interval_deduplication_and_denominator_zero_na(self):
        self.assertEqual(merge_intervals([(0.0, 0.8), (0.4, 1.0), (2.0, 2.0)]), [(0.0, 1.0)])

        # Without deduplication, 0.8 + 0.6 = 1.4s would falsely fall into >1-5s.
        # With deduplication, merged speech is exactly 1.0s -> <=1s bucket!
        gt = {
            "turns": [
                {"start": 0.0, "end": 0.8, "speaker": "DUP_SPK", "text": "重疊一"},
                {"start": 0.4, "end": 1.0, "speaker": "DUP_SPK", "text": "重疊二"},
            ]
        }
        pred = {
            "backend": "cohere-2b-senko",
            "diarization_raw": [{"start": 0.0, "end": 1.0, "speaker": "H0"}],
            "diarization_merged": [{"start": 0.0, "end": 1.0, "speaker": "H0"}],
            "turns": [{"start": 0.0, "end": 1.0, "speaker": "H0", "text": "重疊"}],
        }
        diag = diagnose_missed_speakers(gt, pred, slice_name="self_overlap")
        self.assertEqual(diag["gt_buckets"]["<=1s"]["speaker_count"], 1)
        self.assertAlmostEqual(diag["gt_buckets"]["<=1s"]["ref_speech_seconds"], 1.0, places=6)
        self.assertEqual(diag["gt_buckets"][">1-5s"]["speaker_count"], 0)
        self.assertEqual(diag["gt_buckets"][">5s"]["speaker_count"], 0)

        final_buckets = diag["stages"]["final"]["buckets"]
        self.assertEqual(final_buckets["<=1s"]["any_pred_coverage_rate"], 1.0)
        self.assertEqual(final_buckets["<=1s"]["attribution_accuracy_rate"], 1.0)

        # Denominator-zero buckets MUST return None (rendered as N/A, never 0.0).
        for empty_bucket in (">1-5s", ">5s"):
            self.assertEqual(final_buckets[empty_bucket]["ref_speech_seconds"], 0.0)
            self.assertIsNone(final_buckets[empty_bucket]["any_pred_coverage_rate"])
            self.assertIsNone(final_buckets[empty_bucket]["attribution_accuracy_rate"])

        agg = aggregate_speaker_diagnostics([diag])
        md = render_speakers_markdown(agg)
        self.assertIn("| `>1-5s` | 0 | 0 | 0.000 | N/A | N/A |", md)

    def test_empty_output_handling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = _make_synthetic_workspace(Path(tmpdir))
            wav_sha = _sha256_file(ws["wav"])
            empty_pred = _make_pred_payload(
                audio_sha256=wav_sha,
                turns=[],
                diarization_raw=[],
                diarization_merged=[],
                processing_seconds=None,  # Missing runtime must remain None, never 0
            )
            pred_path = ws["results"] / "synth_short_cohere_2b_senko.json"
            pred_path.write_text(json.dumps(empty_pred, ensure_ascii=False), encoding="utf-8")

            manifest = json.loads(ws["manifest"].read_text(encoding="utf-8"))
            ver = verify_manifest_files(manifest, ws["root"])
            inv = inventory_predictions(list_prediction_json_files(ws["results"]), ver)
            report = rescore_baseline_batch(inv, ver, ws["root"], Path(tmpdir) / "scores", repo_root=REPO_ROOT)

            row = report["rows"][0]
            self.assertEqual(row["text_metrics"]["cer"], 1.0)
            self.assertEqual(row["full_metrics"]["cpcer"], 1.0)
            self.assertEqual(row["full_metrics"]["hyp_speakers"], 0)
            self.assertIsNone(row["historical_runtime"]["processing_seconds"])
            self.assertIsNone(row["historical_runtime"]["peak_mlx_gib"])

            gt_data = json.loads(ws["gt"].read_text(encoding="utf-8"))
            diag = diagnose_missed_speakers(gt_data, empty_pred, slice_name="synth_short")
            self.assertEqual(diag["speaker_counts"]["diarization_raw"], 0)
            self.assertEqual(diag["speaker_counts"]["final"], 0)
            self.assertEqual(diag["stages"]["final"]["buckets"]["<=1s"]["any_pred_coverage_rate"], 0.0)
            self.assertEqual(diag["stages"]["final"]["buckets"]["<=1s"]["attribution_accuracy_rate"], 0.0)
            self.assertIsNone(diag["stages"]["final"]["buckets"][">1-5s"]["any_pred_coverage_rate"])

            # Empty GT + empty prediction -> all buckets denominator-zero N/A.
            empty_gt_diag = diagnose_missed_speakers({"turns": []}, empty_pred, slice_name="empty_gt")
            self.assertEqual(empty_gt_diag["speaker_counts"]["gt"], 0)
            self.assertIsNone(empty_gt_diag["stages"]["final"]["buckets"]["all"]["any_pred_coverage_rate"])

    def test_mismatched_sha256_missing_provenance_and_duplicate_sample_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = _make_synthetic_workspace(Path(tmpdir))
            manifest = json.loads(ws["manifest"].read_text(encoding="utf-8"))

            # 1) Legacy prediction without provenance -> valid to rescore, but NEVER claims inference-time hash verification.
            legacy_path = ws["results"] / "synth_short_cohere_2b_senko.json"
            legacy_path.write_text(
                json.dumps(_make_pred_payload(include_provenance=False, turns=[]), ensure_ascii=False),
                encoding="utf-8",
            )
            ver_ok = verify_manifest_files(manifest, ws["root"])
            inv_legacy = inventory_predictions([legacy_path], ver_ok)
            self.assertEqual(inv_legacy["valid_count"], 1)
            self.assertEqual(
                inv_legacy["valid"][0]["audio_hash_inference_status"],
                "unknown_not_recorded_at_inference",
            )
            reuse = build_reuse_metadata(inv_legacy["records"], manifest, ver_ok)
            self.assertEqual(reuse["entries"][0]["audio_sha256_recorded_at_inference"], "unknown")
            self.assertEqual(reuse["entries"][0]["language"], "unknown")
            self.assertEqual(reuse["entries"][0]["prompt"], "unknown")

            # 2) Prediction recording wrong audio_sha256 -> isolated!
            bad_hash_path = ws["results"] / "synth_short_cohere_nano_senko.json"
            bad_hash_path.write_text(
                json.dumps(
                    _make_pred_payload(
                        backend="cohere-nano-senko",
                        audio_sha256="0" * 64,
                        turns=[],
                    ),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            inv_bad_hash = inventory_predictions([bad_hash_path], ver_ok)
            self.assertEqual(inv_bad_hash["valid_count"], 0)
            self.assertEqual(inv_bad_hash["isolated_count"], 1)
            self.assertIn("recorded_audio_sha256_mismatch", inv_bad_hash["isolated"][0]["issues"])

            # 3) Duplicate sample in same batch -> BOTH files isolated (never silently overwritten/skipped)!
            dup_a = ws["results"] / "synth_short_dup_a.json"
            dup_b = ws["results"] / "synth_short_dup_b.json"
            wav_sha = _sha256_file(ws["wav"])
            good_payload = _make_pred_payload(backend="cohere-2b-pyannote", audio_sha256=wav_sha, turns=[])
            dup_a.write_text(json.dumps(good_payload, ensure_ascii=False), encoding="utf-8")
            dup_b.write_text(json.dumps(good_payload, ensure_ascii=False), encoding="utf-8")
            inv_dup = inventory_predictions([dup_a, dup_b], ver_ok)
            self.assertEqual(inv_dup["valid_count"], 0)
            self.assertEqual(inv_dup["isolated_count"], 2)
            self.assertEqual(len(inv_dup["duplicate_groups"]), 1)
            for rec in inv_dup["isolated"]:
                self.assertIn("duplicate_sample", rec["issues"])

            # 4) Tampered WAV on disk -> manifest verification catches SHA-256 mismatch & isolates prediction!
            ws["wav"].write_bytes(b"corrupted-wav-bytes")
            ver_bad = verify_manifest_files(manifest, ws["root"])
            self.assertFalse(ver_bad["all_ok"])
            self.assertIn("wav_sha256_mismatch", ver_bad["by_name"]["synth_short"]["issues"])
            inv_after_tamper = inventory_predictions([legacy_path], ver_bad)
            self.assertEqual(inv_after_tamper["valid_count"], 0)
            self.assertEqual(inv_after_tamper["isolated_count"], 1)
            self.assertIn("manifest_slice_verification_failed", inv_after_tamper["isolated"][0]["issues"])

            # 5) Manifest comparison detects differences against a modified copy.
            alt_manifest = Path(tmpdir) / "alt_manifest.json"
            alt_data = json.loads(ws["manifest"].read_text(encoding="utf-8"))
            alt_data["slices"][0]["audio_seconds"] = 99.0
            alt_manifest.write_text(json.dumps(alt_data), encoding="utf-8")
            cmp_res = compare_manifests(ws["manifest"], alt_manifest)
            self.assertFalse(cmp_res["parsed_json_identical"])
            self.assertIn("slice_mismatch:synth_short", cmp_res["differences"])

    def test_guard_pairing_hash_reuse_non_independence_and_config_mismatch_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ws = _make_synthetic_workspace(root)
            wav_sha = _sha256_file(ws["wav"])
            manifest = json.loads(ws["manifest"].read_text(encoding="utf-8"))
            ver = verify_manifest_files(manifest, ws["root"])

            off_dir = root / "guard" / "off"
            on_dir = root / "guard" / "on"
            confirm_dir = root / "guard" / "confirm"
            for d in (off_dir, on_dir, confirm_dir):
                d.mkdir(parents=True, exist_ok=True)

            off_turns = [
                {"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準基準基準"},
                {"start": 11.0, "end": 11.8, "speaker": "S1", "text": "好的"},
            ]
            on_turns = [
                {"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準"},
                {"start": 11.0, "end": 11.8, "speaker": "S1", "text": "好的"},
            ]
            guard_tel = {
                "enabled": True,
                "token_telemetry": "observed",
                "counts": {"candidates": 1, "triggered": 1, "rerun": 1, "adopted": 1, "reverted": 0, "budget_skipped": 0, "needs_review": 0},
                "seconds": {"rerun_adopted": 0.4, "rerun_discarded": 0.0, "rerun_total": 0.4, "guard_overhead": 0.01, "guard_total": 0.41},
                "windows": [{"index": 0, "start": 0.0, "end": 10.0, "duration": 10.0, "split_at": 5.0, "status": "adopted", "review_required": False, "strong": ["phrase_repeat"], "auxiliary": [], "failures": [], "rerun_seconds": 0.4}],
            }

            # Valid OFF + unpaired vibevoice OFF
            off_pred = _make_pred_payload(
                backend="cohere-2b-senko",
                audio_sha256=wav_sha,
                turns=off_turns,
                guard_enabled=False,
                processing_seconds=10.0,
            )
            (off_dir / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(off_pred, ensure_ascii=False), encoding="utf-8"
            )
            (off_dir / "synth_short_vibevoice.json").write_text(
                json.dumps(
                    _make_pred_payload(backend="vibevoice", audio_sha256=wav_sha, turns=off_turns),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            # Also add OFF for nano so we can test non-guard config mismatch isolation.
            (off_dir / "synth_short_cohere_nano_senko.json").write_text(
                json.dumps(
                    _make_pred_payload(
                        backend="cohere-nano-senko",
                        audio_sha256=wav_sha,
                        turns=off_turns,
                        senko_mer_cos=0.81,
                    ),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # Primary ON: matching cohere-2b-senko + mismatched non-guard config cohere-nano-senko
            on_pred_bytes = json.dumps(
                _make_pred_payload(
                    backend="cohere-2b-senko",
                    audio_sha256=wav_sha,
                    turns=on_turns,
                    guard_enabled=True,
                    processing_seconds=10.41,
                    guard_telemetry=guard_tel,
                ),
                ensure_ascii=False,
            )
            (on_dir / "synth_short_cohere_2b_senko.json").write_text(on_pred_bytes, encoding="utf-8")
            (on_dir / "synth_short_cohere_nano_senko.json").write_text(
                json.dumps(
                    _make_pred_payload(
                        backend="cohere-nano-senko",
                        audio_sha256=wav_sha,
                        turns=on_turns,
                        guard_enabled=True,
                        senko_mer_cos=0.90,  # Different non-guard setting!
                        guard_telemetry=guard_tel,
                    ),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # Confirmation rerun ON: byte-identical prediction to primary ON -> triggers exact hash reuse
            # on BOTH OFF and ON, and must NOT count as a new independent sample!
            (confirm_dir / "synth_short_cohere_2b_senko.json").write_text(on_pred_bytes, encoding="utf-8")

            off_inv = inventory_predictions(list_prediction_json_files(off_dir), ver, batch_label="r2_off")
            on_inv = inventory_predictions(list_prediction_json_files(on_dir), ver, batch_label="r2_on")
            conf_inv = inventory_predictions(list_prediction_json_files(confirm_dir), ver, batch_label="r3_on")

            report = evaluate_guard_batches(
                off_inventory=off_inv,
                on_batches=[("r2_on", on_inv, False), ("r3_on", conf_inv, True)],
                manifest_verification=ver,
                data_root=ws["root"],
                out_scores_dir=root / "guard_scores",
                repo_root=REPO_ROOT,
            )

            self.assertEqual(report["unique_independent_pairs"], 1)
            self.assertEqual(report["total_paired_evaluations"], 2)
            self.assertEqual(report["confirmation_rerun_evaluations"], 1)
            # 2 unique predictions scored (OFF + ON); confirmation batch reuses BOTH via exact SHA-256!
            self.assertEqual(report["unique_scores_computed"], 2)
            self.assertEqual(report["score_reuse_hits"], 2)

            # Mismatched non-guard config (cohere-nano-senko) must be isolated, not paired.
            self.assertEqual(len(report["isolated_pairs"]), 1)
            self.assertIn("non_guard_config_mismatch", report["isolated_pairs"][0]["reasons"])

            # Unpaired OFF includes vibevoice and the isolated nano.
            unpaired_backends = {item["backend"] for item in report["unpaired_off"]}
            self.assertIn("vibevoice", unpaired_backends)

            # Verify ON - OFF delta shows CER drop (-4 insertions / 12 ref chars) & cost ratio.
            primary_batch = report["batches"][0]
            self.assertFalse(primary_batch["is_confirmation_rerun"])
            self.assertTrue(primary_batch["counts_as_new_independent_sample"])
            self.assertEqual(primary_batch["triggered_windows_total"], 1)
            self.assertEqual(primary_batch["adopted_windows_total"], 1)
            self.assertEqual(primary_batch["reverted_windows_total"], 0)
            self.assertAlmostEqual(primary_batch["guard_cost_ratio_of_off_processing"], 0.041, places=6)
            pair = primary_batch["pairs"][0]
            self.assertEqual(pair["delta_on_minus_off"]["insertions"], -4)
            self.assertLess(pair["delta_on_minus_off"]["cer_ratio"], 0.0)

            confirm_batch = report["batches"][1]
            self.assertTrue(confirm_batch["is_confirmation_rerun"])
            self.assertFalse(confirm_batch["counts_as_new_independent_sample"])
            self.assertTrue(confirm_batch["pairs"][0]["off_source"]["score_reuse"]["reused"])
            self.assertTrue(confirm_batch["pairs"][0]["on_source"]["score_reuse"]["reused"])

    def test_cli_runs_from_tmp_into_fresh_dir_and_does_not_import_mlx(self):
        # Verify offline import hygiene (no mlx / torch imported).
        import_check = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; import src.eval.baseline_audit, scripts.audit_m4_baseline; "
                    "assert 'mlx' not in sys.modules and 'torch' not in sys.modules"
                ),
            ],
            cwd="/tmp",
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(import_check.returncode, 0, msg=import_check.stderr)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ws = _make_synthetic_workspace(root)
            wav_sha = _sha256_file(ws["wav"])
            pred = _make_pred_payload(
                audio_sha256=wav_sha,
                turns=[{"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準"}],
                diarization_raw=[{"start": 0.0, "end": 10.0, "speaker": "S0"}],
                diarization_merged=[{"start": 0.0, "end": 10.0, "speaker": "S0"}],
            )
            (ws["results"] / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(pred, ensure_ascii=False), encoding="utf-8"
            )
            out_dir = root / "fresh_out"
            script = REPO_ROOT / "scripts" / "audit_m4_baseline.py"
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "UV_OFFLINE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            env.pop("PYTHONPATH", None)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(script),
                    "all",
                    "--manifest",
                    str(ws["manifest"]),
                    "--compare-manifest",
                    str(ws["manifest"]),
                    "--data-root",
                    str(ws["root"]),
                    "--results-dir",
                    str(ws["results"]),
                    "--out-dir",
                    str(out_dir),
                    "--write-sha256sums",
                ],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            for fname in (
                "a01_inventory.json",
                "a01_inventory.md",
                "a02_rescore.json",
                "a02_rescore.md",
                "a04_speakers.json",
                "a04_speakers.md",
                "a06_reuse_metadata.json",
                "SHA256SUMS.txt",
            ):
                self.assertTrue((out_dir / fname).is_file(), msg=f"Missing output: {fname}")
            sums_text = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
            self.assertIn("a02_scores/synth_short_cohere_2b_senko.score.json", sums_text)

    def test_r1_01_missing_dir_backend_contradiction_and_adjacent_score_matching(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ws = _make_synthetic_workspace(root)
            wav_sha = _sha256_file(ws["wav"])
            manifest = json.loads(ws["manifest"].read_text(encoding="utf-8"))
            ver = verify_manifest_files(manifest, ws["root"])
            script = REPO_ROOT / "scripts" / "audit_m4_baseline.py"
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "UV_OFFLINE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }

            # 1) Missing required input directories must fail with non-zero exit & clear reason.
            missing_dir = root / "does_not_exist"
            for subcmd, extra in (
                ("rescore", ["--results-dir", str(missing_dir)]),
                ("speakers", ["--results-dir", str(missing_dir)]),
                ("inventory", ["--results-dir", f"b1={missing_dir}"]),
                ("guard", ["--off-dir", str(missing_dir)]),
                ("all", ["--results-dir", str(missing_dir)]),
            ):
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(script),
                        subcmd,
                        "--manifest",
                        str(ws["manifest"]),
                        "--data-root",
                        str(ws["root"]),
                        "--out-dir",
                        str(root / f"out_{subcmd}"),
                        *extra,
                    ],
                    cwd="/tmp",
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0, msg=f"{subcmd} unexpectedly exited 0 on missing dir")
                self.assertIn("does not exist", proc.stderr)

            # 2) Top-level backend contradicting effective_config.backend must be isolated.
            contra_pred = _make_pred_payload(
                backend="cohere-2b-senko",
                audio_sha256=wav_sha,
                turns=[{"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準"}],
            )
            contra_pred["provenance"]["effective_config"]["backend"] = "cohere-nano-senko"
            contra_path = ws["results"] / "synth_short_contra.json"
            contra_path.write_text(json.dumps(contra_pred, ensure_ascii=False), encoding="utf-8")
            inv_contra = inventory_predictions([contra_path], ver)
            self.assertEqual(inv_contra["valid_count"], 0)
            self.assertEqual(inv_contra["isolated_count"], 1)
            self.assertIn("backend_config_mismatch", inv_contra["isolated"][0]["issues"])

            # 3) Adjacent score matching (shared A-02 & A-03): wrong metadata, index-1 match,
            #    duplicate matches, and legitimate historical missing sub-fields.
            turns = [
                {"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準"},
                {"start": 11.0, "end": 11.8, "speaker": "S1", "text": "好的"},
            ]
            pred_path = ws["results"] / "synth_short_cohere_2b_senko.json"
            pred_path.write_text(
                json.dumps(_make_pred_payload(audio_sha256=wav_sha, turns=turns), ensure_ascii=False),
                encoding="utf-8",
            )
            adj_path = pred_path.with_suffix(".score.json")
            gt_data = json.loads(ws["gt"].read_text(encoding="utf-8"))
            exact_row = {
                "file": pred_path.name,
                "backend": "cohere-2b-senko",
                "cer": compute_cer("今天開會討論模型基準好的", "今天開會討論模型基準好的"),
                "cpcer": compute_cpcer(gt_data["turns"], turns),
                "der_collar": compute_der(gt_data["turns"], turns, collar=0.25),
                "der_strict": compute_der(gt_data["turns"], turns, collar=0.0),
            }
            wrong_row = {
                "file": "other_pred.json",
                "backend": "other-backend",
                "cer": {"cer": 0.12345},
                "cpcer": {"cpcer": 0.12345, "edits": 99, "hyp_chars": 99, "speaker_mapping": {}},
                "der_collar": {"der": 0.12345},
                "der_strict": {"der": 0.12345},
            }

            # 3a) Wrong GT, window, collar, file, backend -> rejected, new score preserved, diff=None.
            adj_path.write_text(
                json.dumps(
                    {
                        "gt": "other_gt.json",
                        "window_start": 1.0,
                        "window_end": 5.0,
                        "collar": 0.5,
                        "results": [wrong_row],
                    }
                ),
                encoding="utf-8",
            )
            inv_ok = inventory_predictions([pred_path], ver)
            rep_wrong = rescore_baseline_batch(inv_ok, ver, ws["root"], root / "s_wrong", repo_root=REPO_ROOT)
            d_wrong = rep_wrong["rows"][0]["diff_vs_existing_score"]
            self.assertEqual(d_wrong["status"], "adjacent_score_not_comparable")
            self.assertFalse(d_wrong["comparable"])
            self.assertIsNone(d_wrong["cpcer_old"])
            self.assertIsNone(d_wrong["cpcer_diff_ratio"])
            self.assertEqual(d_wrong["cpcer_new"], 0.0)
            for reason in ("gt_mismatch", "window_start_mismatch", "window_end_mismatch", "collar_mismatch"):
                self.assertIn(reason, d_wrong["incomparable_reasons"])

            # 3b) Correct row at index 1 (results[1]) after unrelated results[0] -> uniquely matched!
            adj_path.write_text(
                json.dumps(
                    {
                        "gt": ws["gt"].name,
                        "window_start": None,
                        "window_end": None,
                        "collar": 0.25,
                        "results": [wrong_row, exact_row],
                    }
                ),
                encoding="utf-8",
            )
            d_second = compare_with_adjacent_score(
                exact_row,
                adj_path,
                expected_gt_name=ws["gt"].name,
                expected_pred_file=pred_path.name,
                expected_backend="cohere-2b-senko",
                expected_collar=0.25,
            )
            self.assertTrue(d_second["comparable"])
            self.assertEqual(d_second["status"], "exact_match")
            self.assertEqual(d_second["cpcer_diff_ratio"], 0.0)

            # 3c) Duplicate matching rows -> rejected as ambiguous!
            adj_path.write_text(
                json.dumps(
                    {
                        "gt": ws["gt"].name,
                        "window_start": None,
                        "window_end": None,
                        "collar": 0.25,
                        "results": [exact_row, dict(exact_row)],
                    }
                ),
                encoding="utf-8",
            )
            d_dup = compare_with_adjacent_score(
                exact_row,
                adj_path,
                expected_gt_name=ws["gt"].name,
                expected_pred_file=pred_path.name,
                expected_backend="cohere-2b-senko",
                expected_collar=0.25,
            )
            self.assertEqual(d_dup["status"], "adjacent_score_ambiguous_matches")
            self.assertIsNone(d_dup["cpcer_diff_ratio"])

            # 3d) Legitimate historical missing sub-fields (e.g. der_strict, cpcer.edits/speaker_mapping omitted).
            legacy_row = {
                "file": pred_path.name,
                "backend": "cohere-2b-senko",
                "cer": {"cer": 0.0},
                "cpcer": {"cpcer": 0.0},
                "der_collar": {"der": 0.0, "collar": 0.25},
            }
            adj_path.write_text(
                json.dumps({"gt": ws["gt"].name, "results": [legacy_row]}),
                encoding="utf-8",
            )
            d_legacy = compare_with_adjacent_score(
                exact_row,
                adj_path,
                expected_gt_name=ws["gt"].name,
                expected_pred_file=pred_path.name,
                expected_backend="cohere-2b-senko",
                expected_collar=0.25,
            )
            self.assertTrue(d_legacy["comparable"])
            self.assertEqual(d_legacy["status"], "exact_match_with_historical_missing_fields")
            self.assertEqual(d_legacy["cpcer_diff_ratio"], 0.0)
            self.assertIsNone(d_legacy["der_strict_old"])
            self.assertIn("der_strict", d_legacy["missing_historical_fields"])

            # 3e) Guard ON uses the exact same shared adjacent-score validation.
            off_d = root / "g_off"
            on_d = root / "g_on"
            off_d.mkdir()
            on_d.mkdir()
            (off_d / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(_make_pred_payload(audio_sha256=wav_sha, turns=turns, guard_enabled=False), ensure_ascii=False),
                encoding="utf-8",
            )
            on_file = on_d / "synth_short_cohere_2b_senko.json"
            on_file.write_text(
                json.dumps(_make_pred_payload(audio_sha256=wav_sha, turns=turns, guard_enabled=True), ensure_ascii=False),
                encoding="utf-8",
            )
            on_file.with_suffix(".score.json").write_text(
                json.dumps({"gt": "wrong_gt.json", "collar": 0.25, "results": [wrong_row]}),
                encoding="utf-8",
            )
            g_rep = evaluate_guard_batches(
                off_inventory=inventory_predictions(list_prediction_json_files(off_d), ver, batch_label="g_off"),
                on_batches=[("g_on", inventory_predictions(list_prediction_json_files(on_d), ver, batch_label="g_on"), False)],
                manifest_verification=ver,
                data_root=ws["root"],
                out_scores_dir=root / "g_scores",
                repo_root=REPO_ROOT,
            )
            on_adj = g_rep["batches"][0]["pairs"][0]["on_vs_adjacent_score_diff"]
            self.assertEqual(on_adj["status"], "adjacent_score_not_comparable")
            self.assertIsNone(on_adj["cpcer_old"])

    def test_r1_02_output_safety_rejects_traversal_collisions_without_partial_writes(self):
        for bad in ("", " ", ".", "..", "../escape", "a/../b", "/abs/path", "sub/dir", "a\\b", "c:drive", ".hidden"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_safe_filename_component(bad)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ws = _make_synthetic_workspace(root)
            wav_sha = _sha256_file(ws["wav"])
            manifest = json.loads(ws["manifest"].read_text(encoding="utf-8"))
            ver = verify_manifest_files(manifest, ws["root"])

            off_d = root / "off"
            on_ok_d = root / "on_ok"
            on_bad_d = root / "on_bad"
            for d in (off_d, on_ok_d, on_bad_d):
                d.mkdir()

            turns = [{"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準"}]
            (off_d / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(_make_pred_payload(audio_sha256=wav_sha, turns=turns, guard_enabled=False), ensure_ascii=False),
                encoding="utf-8",
            )
            on_bytes = json.dumps(_make_pred_payload(audio_sha256=wav_sha, turns=turns, guard_enabled=True), ensure_ascii=False)
            (on_ok_d / "synth_short_cohere_2b_senko.json").write_text(on_bytes, encoding="utf-8")
            (on_bad_d / "synth_short_cohere_2b_senko.json").write_text(on_bytes, encoding="utf-8")

            # Nested scores directory with a pre-existing sentinel file outside scores/.
            parent_box = root / "box"
            scores_dir = parent_box / "scores"
            scores_dir.mkdir(parents=True)
            sentinel = parent_box / "escape__synth_short_cohere_2b_senko.score.json"
            sentinel.write_text("DO_NOT_OVERWRITE", encoding="utf-8")

            off_inv = inventory_predictions(list_prediction_json_files(off_d), ver, batch_label="r2_off")
            on_ok_inv = inventory_predictions(list_prediction_json_files(on_ok_d), ver, batch_label="r2_on")
            on_bad_inv = inventory_predictions(list_prediction_json_files(on_bad_d), ver, batch_label="../escape")

            # 1) Traversal in SECOND batch must fail up front without writing FIRST batch or touching sentinel!
            with self.assertRaises(ValueError):
                evaluate_guard_batches(
                    off_inventory=off_inv,
                    on_batches=[("r2_on", on_ok_inv, False), ("../escape", on_bad_inv, True)],
                    manifest_verification=ver,
                    data_root=ws["root"],
                    out_scores_dir=scores_dir,
                    repo_root=REPO_ROOT,
                )
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "DO_NOT_OVERWRITE")
            self.assertEqual(list(scores_dir.iterdir()), [])
            self.assertEqual(sorted(p.name for p in parent_box.iterdir()), ["escape__synth_short_cohere_2b_senko.score.json", "scores"])

            # 2) Duplicate batch labels (OFF == ON, and ON == confirm) rejected before any writes.
            for batches in (
                [("r2_off", on_ok_inv, False)],
                [("r2_on", on_ok_inv, False), ("r2_on", on_bad_inv, True)],
            ):
                with self.assertRaises(ValueError):
                    evaluate_guard_batches(
                        off_inventory=off_inv,
                        on_batches=batches,
                        manifest_verification=ver,
                        data_root=ws["root"],
                        out_scores_dir=scores_dir,
                        repo_root=REPO_ROOT,
                    )
                self.assertEqual(list(scores_dir.iterdir()), [])

            # 3) CLI rejects unsafe / duplicate labels without creating files or touching sentinel.
            script = REPO_ROOT / "scripts" / "audit_m4_baseline.py"
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "UV_OFFLINE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            for cli_args in (
                ["--off-label", "r2_off", "--on-batch", f"../escape={on_bad_d}"],
                ["--off-label", "dup", "--on-batch", f"dup={on_ok_d}"],
                ["--off-label", "r2_off", "--on-batch", f"same={on_ok_d}", "--confirm-batch", f"same={on_bad_d}"],
            ):
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(script),
                        "guard",
                        "--manifest",
                        str(ws["manifest"]),
                        "--data-root",
                        str(ws["root"]),
                        "--off-dir",
                        str(off_d),
                        "--out-dir",
                        str(parent_box / "cli_out"),
                        *cli_args,
                    ],
                    cwd="/tmp",
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "DO_NOT_OVERWRITE")
            self.assertFalse((parent_box / "cli_out").exists())

            # 4) Legal OFF hash reuse across valid distinct primary + confirmation labels still succeeds.
            conf_ok_inv = inventory_predictions(list_prediction_json_files(on_bad_d), ver, batch_label="r3_on")
            ok_rep = evaluate_guard_batches(
                off_inventory=off_inv,
                on_batches=[("r2_on", on_ok_inv, False), ("r3_on", conf_ok_inv, True)],
                manifest_verification=ver,
                data_root=ws["root"],
                out_scores_dir=scores_dir,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(ok_rep["unique_independent_pairs"], 1)
            self.assertEqual(ok_rep["confirmation_rerun_evaluations"], 1)
            self.assertGreaterEqual(ok_rep["score_reuse_hits"], 1)

    def test_r1_03_guard_independent_denominator_orphan_confirm_missing_telemetry_and_true_zero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ws = _make_synthetic_workspace(root)
            wav_sha = _sha256_file(ws["wav"])
            manifest = json.loads(ws["manifest"].read_text(encoding="utf-8"))
            ver = verify_manifest_files(manifest, ws["root"])

            turns = [{"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準"}]
            tel_zero = {
                "enabled": True,
                "counts": {"triggered": 0, "adopted": 0, "reverted": 0},
                "seconds": {"rerun_total": 0.0, "guard_overhead": 0.005, "guard_total": 0.005},
                "windows": [],
            }
            tel_one = {
                "enabled": True,
                "counts": {"triggered": 1, "adopted": 1, "reverted": 0},
                "seconds": {"rerun_total": 0.4, "guard_overhead": 0.01, "guard_total": 0.41},
                "windows": [],
            }

            off_d = root / "off"
            off_d.mkdir()
            (off_d / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(_make_pred_payload(backend="cohere-2b-senko", audio_sha256=wav_sha, turns=turns), ensure_ascii=False),
                encoding="utf-8",
            )
            (off_d / "synth_short_cohere_nano_senko.json").write_text(
                json.dumps(_make_pred_payload(backend="cohere-nano-senko", audio_sha256=wav_sha, turns=turns), ensure_ascii=False),
                encoding="utf-8",
            )
            off_inv = inventory_predictions(list_prediction_json_files(off_d), ver, batch_label="off")

            # Case A: Confirmation-only (no primary batch) + missing telemetry -> independent=0, orphan=1, totals=None.
            conf_only_d = root / "conf_only"
            conf_only_d.mkdir()
            (conf_only_d / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(_make_pred_payload(audio_sha256=wav_sha, turns=turns, guard_enabled=True, guard_telemetry=None), ensure_ascii=False),
                encoding="utf-8",
            )
            rep_orphan = evaluate_guard_batches(
                off_inventory=off_inv,
                on_batches=[("r3_on", inventory_predictions(list_prediction_json_files(conf_only_d), ver, batch_label="r3_on"), True)],
                manifest_verification=ver,
                data_root=ws["root"],
                out_scores_dir=root / "sc_orphan",
                repo_root=REPO_ROOT,
            )
            self.assertEqual(rep_orphan["unique_independent_pairs"], 0)
            self.assertEqual(rep_orphan["confirmation_rerun_evaluations"], 0)
            self.assertEqual(rep_orphan["orphan_confirmation_count"], 1)
            self.assertIn("missing_valid_primary_pair", rep_orphan["batches"][0]["isolated"][0]["reasons"])
            self.assertIsNone(rep_orphan["batches"][0]["triggered_windows_total"])

            # Case B: Primary has mismatched non-guard config, confirmation is config-valid -> independent=0, orphan=1!
            prim_bad_d = root / "prim_bad"
            prim_bad_d.mkdir()
            (prim_bad_d / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(
                    _make_pred_payload(audio_sha256=wav_sha, turns=turns, guard_enabled=True, senko_mer_cos=0.95, guard_telemetry=tel_one),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rep_prim_bad = evaluate_guard_batches(
                off_inventory=off_inv,
                on_batches=[
                    ("r2_on", inventory_predictions(list_prediction_json_files(prim_bad_d), ver, batch_label="r2_on"), False),
                    ("r3_on", inventory_predictions(list_prediction_json_files(conf_only_d), ver, batch_label="r3_on"), True),
                ],
                manifest_verification=ver,
                data_root=ws["root"],
                out_scores_dir=root / "sc_prim_bad",
                repo_root=REPO_ROOT,
            )
            self.assertEqual(rep_prim_bad["unique_independent_pairs"], 0)
            self.assertEqual(rep_prim_bad["orphan_confirmation_count"], 1)
            conf_iso = rep_prim_bad["batches"][1]["isolated"][0]
            self.assertIn("missing_valid_primary_pair", conf_iso["reasons"])
            self.assertIn("primary_pair_isolated", conf_iso["reasons"])

            # Case C: True zero telemetry preserved as 0/0/0 (not None).
            zero_d = root / "zero"
            zero_d.mkdir()
            (zero_d / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(_make_pred_payload(audio_sha256=wav_sha, turns=turns, guard_enabled=True, guard_telemetry=tel_zero), ensure_ascii=False),
                encoding="utf-8",
            )
            rep_zero = evaluate_guard_batches(
                off_inventory=off_inv,
                on_batches=[("r2_on", inventory_predictions(list_prediction_json_files(zero_d), ver, batch_label="r2_on"), False)],
                manifest_verification=ver,
                data_root=ws["root"],
                out_scores_dir=root / "sc_zero",
                repo_root=REPO_ROOT,
            )
            b_zero = rep_zero["batches"][0]
            self.assertEqual((b_zero["triggered_windows_total"], b_zero["adopted_windows_total"], b_zero["reverted_windows_total"]), (0, 0, 0))
            self.assertIn("`0/0/0`", render_guard_markdown(rep_zero))

            # Case D: All-missing telemetry -> None + Markdown unknown (never 0/0/0).
            rep_missing = evaluate_guard_batches(
                off_inventory=off_inv,
                on_batches=[("r2_on", inventory_predictions(list_prediction_json_files(conf_only_d), ver, batch_label="r2_on"), False)],
                manifest_verification=ver,
                data_root=ws["root"],
                out_scores_dir=root / "sc_missing",
                repo_root=REPO_ROOT,
            )
            b_miss = rep_missing["batches"][0]
            self.assertEqual((b_miss["triggered_windows_total"], b_miss["adopted_windows_total"], b_miss["reverted_windows_total"]), (None, None, None))
            self.assertEqual(b_miss["telemetry_summary"]["triggered"]["observed_pairs"], 0)
            md_miss = render_guard_markdown(rep_missing)
            self.assertIn("trig=unknown (0/1)", md_miss)
            self.assertIn("N/A/N/A/N/A", md_miss)

            # Case E: Partial missing telemetry (1 of 2 pairs has 1/1/0, other lacks cohere_guard) -> None + explicit 1/2 denominator!
            partial_d = root / "partial"
            partial_d.mkdir()
            (partial_d / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(_make_pred_payload(backend="cohere-2b-senko", audio_sha256=wav_sha, turns=turns, guard_enabled=True, guard_telemetry=tel_one), ensure_ascii=False),
                encoding="utf-8",
            )
            (partial_d / "synth_short_cohere_nano_senko.json").write_text(
                json.dumps(_make_pred_payload(backend="cohere-nano-senko", audio_sha256=wav_sha, turns=turns, guard_enabled=True, guard_telemetry=None), ensure_ascii=False),
                encoding="utf-8",
            )
            rep_partial = evaluate_guard_batches(
                off_inventory=off_inv,
                on_batches=[("r2_on", inventory_predictions(list_prediction_json_files(partial_d), ver, batch_label="r2_on"), False)],
                manifest_verification=ver,
                data_root=ws["root"],
                out_scores_dir=root / "sc_partial",
                repo_root=REPO_ROOT,
            )
            b_part = rep_partial["batches"][0]
            self.assertEqual(rep_partial["unique_independent_pairs"], 2)
            self.assertIsNone(b_part["triggered_windows_total"])
            self.assertEqual(b_part["telemetry_summary"]["triggered"], {"observed_pairs": 1, "total_pairs": 2, "observed_sum": 1, "complete": False})
            self.assertIn("trig=unknown (partial 1 over 1/2 pairs)", render_guard_markdown(rep_partial))

    def test_r1_05_default_repo_root_from_tmp_and_dynamic_collar_headers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ws = _make_synthetic_workspace(root)
            wav_sha = _sha256_file(ws["wav"])
            # Introduce 0.35s boundary jitter on REF_LONG [0.0, 10.0] -> [0.35, 10.0]:
            # penalized at collar=0.25s (DER > 0), forgiven at collar=0.50s (DER == 0).
            jitter_turns = [
                {"start": 0.35, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準"},
                {"start": 11.0, "end": 11.8, "speaker": "S1", "text": "好的"},
            ]
            pred_path = ws["results"] / "synth_short_cohere_2b_senko.json"
            pred_path.write_text(
                json.dumps(_make_pred_payload(audio_sha256=wav_sha, turns=jitter_turns), ensure_ascii=False),
                encoding="utf-8",
            )

            # 1) Calling module directly from /tmp OMITTING repo_root resolves repo scorer & scores cleanly.
            probe_code = (
                "import json; from pathlib import Path; "
                "from src.eval.baseline_audit import get_scorer_identity, verify_manifest_files, "
                "inventory_predictions, rescore_baseline_batch; "
                f"ws_root = Path({str(ws['root'])!r}); "
                f"manifest = json.loads(Path({str(ws['manifest'])!r}).read_text(encoding='utf-8')); "
                "sid = get_scorer_identity(); "
                "assert sid['scorer_script_sha256'] and len(sid['scorer_script_sha256']) == 64; "
                "assert sid['metrics_module_sha256'] and len(sid['metrics_module_sha256']) == 64; "
                "ver = verify_manifest_files(manifest, ws_root); "
                f"inv = inventory_predictions([Path({str(pred_path)!r})], ver); "
                f"rep = rescore_baseline_batch(inv, ver, ws_root, Path({str(root / 'default_scores')!r})); "
                "assert rep['scored_count'] == 1; "
                "assert rep['scorer']['scorer_script_sha256'] == sid['scorer_script_sha256']"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", probe_code],
                cwd="/tmp",
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            # 2) Verify default 0.25 and custom 0.5 collar in JSON + A-02 & A-03 Markdown (preserving DER 0s).
            manifest = json.loads(ws["manifest"].read_text(encoding="utf-8"))
            ver = verify_manifest_files(manifest, ws["root"])
            inv = inventory_predictions([pred_path], ver)

            off_d = root / "g_off"
            on_d = root / "g_on"
            off_d.mkdir()
            on_d.mkdir()
            (off_d / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(_make_pred_payload(audio_sha256=wav_sha, turns=jitter_turns, guard_enabled=False), ensure_ascii=False),
                encoding="utf-8",
            )
            (on_d / "synth_short_cohere_2b_senko.json").write_text(
                json.dumps(_make_pred_payload(audio_sha256=wav_sha, turns=jitter_turns, guard_enabled=True), ensure_ascii=False),
                encoding="utf-8",
            )
            off_inv = inventory_predictions(list_prediction_json_files(off_d), ver, batch_label="off")
            on_inv = inventory_predictions(list_prediction_json_files(on_d), ver, batch_label="on")

            for collar_val, expected_hdr, forbidden_hdr in (
                (0.25, "DER ±0.25s", "DER ±0.50s"),
                (0.5, "DER ±0.50s", "DER ±0.25s"),
            ):
                rep = rescore_baseline_batch(
                    inv,
                    ver,
                    ws["root"],
                    root / f"sc_a02_{collar_val}",
                    collar=collar_val,
                )
                self.assertEqual(rep["scorer"]["collar"], collar_val)
                if collar_val == 0.25:
                    self.assertGreater(rep["rows"][0]["full_metrics"]["der_collar"], 0.0)
                else:
                    self.assertEqual(rep["rows"][0]["full_metrics"]["der_collar"], 0.0)
                self.assertGreater(rep["rows"][0]["full_metrics"]["der_strict"], 0.0)
                md_a02 = render_rescore_markdown(rep)
                self.assertIn(expected_hdr, md_a02)
                self.assertNotIn(forbidden_hdr, md_a02)
                self.assertIn("DER 0s", md_a02)

                g_rep = evaluate_guard_batches(
                    off_inventory=off_inv,
                    on_batches=[("on", on_inv, False)],
                    manifest_verification=ver,
                    data_root=ws["root"],
                    out_scores_dir=root / f"sc_a03_{collar_val}",
                    collar=collar_val,
                )
                self.assertEqual(g_rep["scorer"]["collar"], collar_val)
                md_a03 = render_guard_markdown(g_rep)
                self.assertIn(f"{expected_hdr} Δ (pp)", md_a03)
                self.assertNotIn(f"{forbidden_hdr} Δ (pp)", md_a03)
                self.assertIn("DER 0s Δ (pp)", md_a03)

    def test_r1_02_r3_case_insensitive_collision_and_preexisting_target_protection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ws = _make_synthetic_workspace(root)
            wav_sha = _sha256_file(ws["wav"])
            manifest = json.loads(ws["manifest"].read_text(encoding="utf-8"))
            ver = verify_manifest_files(manifest, ws["root"])
            script = REPO_ROOT / "scripts" / "audit_m4_baseline.py"
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "UV_OFFLINE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }

            turns_off = [
                {"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準基準"},
                {"start": 11.0, "end": 11.8, "speaker": "S1", "text": "好的"},
            ]
            turns_on = [
                {"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準"},
                {"start": 11.0, "end": 11.8, "speaker": "S1", "text": "好的"},
            ]
            # Two baseline predictions so pre-placing the LAST target proves zero partial writes from the first.
            (ws["results"] / "synth_short_01_cohere_2b.json").write_text(
                json.dumps(_make_pred_payload(backend="cohere-2b-senko", audio_sha256=wav_sha, turns=turns_on), ensure_ascii=False),
                encoding="utf-8",
            )
            (ws["results"] / "synth_short_02_cohere_nano.json").write_text(
                json.dumps(_make_pred_payload(backend="cohere-nano-senko", audio_sha256=wav_sha, turns=turns_on), ensure_ascii=False),
                encoding="utf-8",
            )

            off_d = root / "off"
            on_d = root / "on"
            conf_d = root / "confirm"
            for d in (off_d, on_d, conf_d):
                d.mkdir()
            (off_d / "synth_short_test.json").write_text(
                json.dumps(_make_pred_payload(backend="cohere-2b-senko", audio_sha256=wav_sha, turns=turns_off, guard_enabled=False), ensure_ascii=False),
                encoding="utf-8",
            )
            on_bytes = json.dumps(
                _make_pred_payload(backend="cohere-2b-senko", audio_sha256=wav_sha, turns=turns_on, guard_enabled=True),
                ensure_ascii=False,
            )
            (on_d / "synth_short_test.json").write_text(on_bytes, encoding="utf-8")
            (conf_d / "synth_short_test.json").write_text(on_bytes, encoding="utf-8")

            # 1) Case-insensitive batch label collision (Pair vs pair) rejected in both CLI and direct call.
            off_inv_pair = inventory_predictions(list_prediction_json_files(off_d), ver, batch_label="Pair")
            on_inv_pair = inventory_predictions(list_prediction_json_files(on_d), ver, batch_label="pair")
            case_dir = root / "case_direct_scores"
            with self.assertRaises(ValueError):
                evaluate_guard_batches(
                    off_inventory=off_inv_pair,
                    on_batches=[("pair", on_inv_pair, False)],
                    manifest_verification=ver,
                    data_root=ws["root"],
                    out_scores_dir=case_dir,
                    repo_root=REPO_ROOT,
                )
            self.assertFalse(case_dir.exists())

            out_case_cli = root / "out_case_cli"
            proc_case = subprocess.run(
                [
                    sys.executable, "-B", str(script), "guard",
                    "--manifest", str(ws["manifest"]),
                    "--data-root", str(ws["root"]),
                    "--off-dir", str(off_d),
                    "--off-label", "Pair",
                    "--on-batch", f"pair={on_d}",
                    "--out-dir", str(out_case_cli),
                ],
                cwd="/tmp", env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc_case.returncode, 0)
            self.assertFalse(out_case_cli.exists())

            # 2) Pre-existing LAST target score file in rescore (direct + CLI) -> error, intact hash, no first-file residue.
            res_out = root / "rescore_preexist"
            res_scores = res_out / "a02_scores"
            res_scores.mkdir(parents=True)
            pre_res = res_scores / "synth_short_02_cohere_nano.score.json"
            pre_res.write_text("SENTINEL_RESCORE_LAST", encoding="utf-8")
            pre_res_sha = _sha256_file(pre_res)

            base_inv = inventory_predictions(list_prediction_json_files(ws["results"]), ver, batch_label="baseline")
            with self.assertRaises(FileExistsError):
                rescore_baseline_batch(base_inv, ver, ws["root"], res_scores, repo_root=REPO_ROOT)
            self.assertEqual(_sha256_file(pre_res), pre_res_sha)
            self.assertEqual([p.name for p in res_scores.iterdir()], [pre_res.name])

            proc_res = subprocess.run(
                [
                    sys.executable, "-B", str(script), "rescore",
                    "--manifest", str(ws["manifest"]),
                    "--data-root", str(ws["root"]),
                    "--results-dir", str(ws["results"]),
                    "--out-dir", str(res_out),
                ],
                cwd="/tmp", env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc_res.returncode, 0)
            self.assertEqual(_sha256_file(pre_res), pre_res_sha)
            self.assertEqual([p.name for p in res_scores.iterdir()], [pre_res.name])

            # 3) Pre-existing LAST Guard target score file (direct + CLI) -> error, intact hash, no OFF residue.
            g_out = root / "guard_preexist"
            g_scores = g_out / "a03_scores"
            g_scores.mkdir(parents=True)
            pre_g = g_scores / "r2_on__synth_short_test.score.json"
            pre_g.write_text("SENTINEL_GUARD_LAST", encoding="utf-8")
            pre_g_sha = _sha256_file(pre_g)

            off_inv = inventory_predictions(list_prediction_json_files(off_d), ver, batch_label="r2_off")
            on_inv = inventory_predictions(list_prediction_json_files(on_d), ver, batch_label="r2_on")
            with self.assertRaises(FileExistsError):
                evaluate_guard_batches(
                    off_inventory=off_inv,
                    on_batches=[("r2_on", on_inv, False)],
                    manifest_verification=ver,
                    data_root=ws["root"],
                    out_scores_dir=g_scores,
                    repo_root=REPO_ROOT,
                )
            self.assertEqual(_sha256_file(pre_g), pre_g_sha)
            self.assertEqual([p.name for p in g_scores.iterdir()], [pre_g.name])

            proc_g = subprocess.run(
                [
                    sys.executable, "-B", str(script), "guard",
                    "--manifest", str(ws["manifest"]),
                    "--data-root", str(ws["root"]),
                    "--off-dir", str(off_d),
                    "--off-label", "r2_off",
                    "--on-batch", f"r2_on={on_d}",
                    "--out-dir", str(g_out),
                ],
                cwd="/tmp", env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc_g.returncode, 0)
            self.assertEqual(_sha256_file(pre_g), pre_g_sha)
            self.assertEqual([p.name for p in g_scores.iterdir()], [pre_g.name])

            # 4) CLI `all`: later Guard conflict (pre-existing a03 target AND Pair vs pair) must leave ZERO a02_scores!
            all_out = root / "all_guard_conflict"
            all_a03 = all_out / "a03_scores"
            all_a03.mkdir(parents=True)
            pre_all = all_a03 / "r2_on__synth_short_test.score.json"
            pre_all.write_text("SENTINEL_ALL_GUARD", encoding="utf-8")
            pre_all_sha = _sha256_file(pre_all)
            proc_all = subprocess.run(
                [
                    sys.executable, "-B", str(script), "all",
                    "--manifest", str(ws["manifest"]),
                    "--data-root", str(ws["root"]),
                    "--results-dir", str(ws["results"]),
                    "--off-dir", str(off_d),
                    "--off-label", "r2_off",
                    "--on-batch", f"r2_on={on_d}",
                    "--out-dir", str(all_out),
                ],
                cwd="/tmp", env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc_all.returncode, 0)
            self.assertEqual(_sha256_file(pre_all), pre_all_sha)
            self.assertFalse((all_out / "a02_scores").exists())
            self.assertFalse((all_out / "a02_rescore.json").exists())

            all_case_out = root / "all_case_conflict"
            proc_all_case = subprocess.run(
                [
                    sys.executable, "-B", str(script), "all",
                    "--manifest", str(ws["manifest"]),
                    "--data-root", str(ws["root"]),
                    "--results-dir", str(ws["results"]),
                    "--off-dir", str(off_d),
                    "--off-label", "Pair",
                    "--on-batch", f"pair={on_d}",
                    "--out-dir", str(all_case_out),
                ],
                cwd="/tmp", env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc_all_case.returncode, 0)
            self.assertFalse(all_case_out.exists())

            # 4b) Dangling relative symlink at target score destination must be rejected without writing through it!
            sym_scores = root / "dangling_sym_scores"
            sym_scores.mkdir(parents=True)
            dangling_target = sym_scores / "nonexistent_local_target"
            sym_link = sym_scores / "synth_short_02_cohere_nano.score.json"
            os.symlink("nonexistent_local_target", sym_link)
            with self.assertRaises(FileExistsError):
                rescore_baseline_batch(base_inv, ver, ws["root"], sym_scores, repo_root=REPO_ROOT)
            self.assertFalse(dangling_target.exists())
            self.assertTrue(sym_link.is_symlink())
            self.assertEqual([p.name for p in sym_scores.iterdir()], [sym_link.name])

            # 5) Positive control: distinct labels write 2 separate score files (distinct names & inodes) + legal OFF reuse!
            ok_scores = root / "ok_guard_scores"
            conf_inv = inventory_predictions(list_prediction_json_files(conf_d), ver, batch_label="r3_on")
            ok_rep = evaluate_guard_batches(
                off_inventory=off_inv,
                on_batches=[("r2_on", on_inv, False), ("r3_on", conf_inv, True)],
                manifest_verification=ver,
                data_root=ws["root"],
                out_scores_dir=ok_scores,
                repo_root=REPO_ROOT,
            )
            written = sorted(ok_scores.iterdir())
            self.assertEqual([p.name for p in written], ["r2_off__synth_short_test.score.json", "r2_on__synth_short_test.score.json"])
            self.assertNotEqual(written[0].stat().st_ino, written[1].stat().st_ino)
            self.assertEqual(ok_rep["unique_scores_computed"], 2)
            self.assertEqual(ok_rep["score_reuse_hits"], 2)

    def test_r1_01_r3_row_collar_contradiction_and_non_finite_old_values_continue_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ws = _make_synthetic_workspace(root)
            wav_sha = _sha256_file(ws["wav"])
            manifest = json.loads(ws["manifest"].read_text(encoding="utf-8"))
            ver = verify_manifest_files(manifest, ws["root"])
            gt_turns = json.loads(ws["gt"].read_text(encoding="utf-8"))["turns"]

            turns = [
                {"start": 0.0, "end": 10.0, "speaker": "S0", "text": "今天開會討論模型基準"},
                {"start": 11.0, "end": 11.8, "speaker": "S1", "text": "好的"},
            ]
            p1 = ws["results"] / "synth_short_01_cohere_2b.json"
            p2 = ws["results"] / "synth_short_02_cohere_nano.json"
            p1.write_text(
                json.dumps(_make_pred_payload(backend="cohere-2b-senko", audio_sha256=wav_sha, turns=turns), ensure_ascii=False),
                encoding="utf-8",
            )
            p2.write_text(
                json.dumps(_make_pred_payload(backend="cohere-nano-senko", audio_sha256=wav_sha, turns=turns), ensure_ascii=False),
                encoding="utf-8",
            )

            def _base_score_payload(pred_file: str, backend: str) -> dict:
                return {
                    "gt": ws["gt"].name,
                    "window_start": None,
                    "window_end": None,
                    "collar": 0.25,
                    "results": [
                        {
                            "file": pred_file,
                            "backend": backend,
                            "cer": compute_cer("今天開會討論模型基準好的", "今天開會討論模型基準好的"),
                            "cpcer": compute_cpcer(gt_turns, turns),
                            "der_collar": compute_der(gt_turns, turns, collar=0.25),
                            "der_strict": compute_der(gt_turns, turns, collar=0.0),
                        }
                    ],
                }

            # p2 always has a clean valid adjacent score -> must succeed with exact_match (true 0.0) in every batch run!
            p2.with_suffix(".score.json").write_text(
                json.dumps(_base_score_payload(p2.name, "cohere-nano-senko"), ensure_ascii=False),
                encoding="utf-8",
            )

            cases = [
                ("row_collar_mismatch", lambda r: (r["der_collar"].update({"collar": 0.5, "der": 0.7})), "adjacent_score_not_comparable", "row_collar_mismatch"),
                ("strict_collar_mismatch", lambda r: (r["der_strict"].update({"collar": 0.5})), "adjacent_score_not_comparable", "der_strict_collar_mismatch"),
                ("cpcer_str_na", lambda r: (r["cpcer"].update({"cpcer": "N/A"})), "adjacent_score_invalid_values", "invalid_old_cpcer"),
                ("cpcer_nan", lambda r: (r["cpcer"].update({"cpcer": float("nan")})), "adjacent_score_invalid_values", "invalid_old_cpcer"),
                ("cpcer_inf", lambda r: (r["cpcer"].update({"cpcer": float("inf")})), "adjacent_score_invalid_values", "invalid_old_cpcer"),
                ("cpcer_bool", lambda r: (r["cpcer"].update({"cpcer": True})), "adjacent_score_invalid_values", "invalid_old_cpcer"),
            ]

            for idx, (tag, mutate, expected_status, expected_reason) in enumerate(cases):
                with self.subTest(case=tag):
                    adj_payload = _base_score_payload(p1.name, "cohere-2b-senko")
                    mutate(adj_payload["results"][0])
                    p1.with_suffix(".score.json").write_text(
                        json.dumps(adj_payload, ensure_ascii=False, allow_nan=True),
                        encoding="utf-8",
                    )
                    inv = inventory_predictions(list_prediction_json_files(ws["results"]), ver, batch_label="baseline")
                    rep = rescore_baseline_batch(inv, ver, ws["root"], root / f"batch_scores_{idx}", repo_root=REPO_ROOT)
                    self.assertEqual(rep["scored_count"], 2)

                    r1, r2 = rep["rows"][0], rep["rows"][1]
                    d1 = r1["diff_vs_existing_score"]
                    self.assertEqual(d1["status"], expected_status)
                    self.assertFalse(d1["comparable"])
                    self.assertIn(expected_reason, d1["incomparable_reasons"])
                    self.assertEqual(d1["cpcer_new"], 0.0)
                    self.assertEqual(d1["der_collar_new"], 0.0)
                    self.assertIsNone(d1["cpcer_diff_ratio"])
                    self.assertIsNone(d1["der_collar_diff_pp"])
                    self.assertIsNone(d1["der_strict_diff_ratio"])

                    # Second prediction in the same batch must complete normally with true zero diff!
                    d2 = r2["diff_vs_existing_score"]
                    self.assertTrue(d2["comparable"])
                    self.assertEqual(d2["status"], "exact_match")
                    self.assertEqual(d2["cpcer_diff_ratio"], 0.0)

            # Verify Guard ON uses the exact same shared comparator on row collar mismatch & cpcer="N/A".
            off_d = root / "g_off"
            on_d = root / "g_on"
            off_d.mkdir()
            on_d.mkdir()
            (off_d / "synth_short_01_cohere_2b.json").write_text(
                json.dumps(_make_pred_payload(backend="cohere-2b-senko", audio_sha256=wav_sha, turns=turns, guard_enabled=False), ensure_ascii=False),
                encoding="utf-8",
            )
            on_f = on_d / "synth_short_01_cohere_2b.json"
            on_f.write_text(
                json.dumps(_make_pred_payload(backend="cohere-2b-senko", audio_sha256=wav_sha, turns=turns, guard_enabled=True), ensure_ascii=False),
                encoding="utf-8",
            )
            bad_on_adj = _base_score_payload(on_f.name, "cohere-2b-senko")
            bad_on_adj["results"][0]["der_collar"].update({"collar": 0.5, "der": 0.7})
            on_f.with_suffix(".score.json").write_text(json.dumps(bad_on_adj, ensure_ascii=False), encoding="utf-8")

            g_rep = evaluate_guard_batches(
                off_inventory=inventory_predictions(list_prediction_json_files(off_d), ver, batch_label="g_off"),
                on_batches=[("g_on", inventory_predictions(list_prediction_json_files(on_d), ver, batch_label="g_on"), False)],
                manifest_verification=ver,
                data_root=ws["root"],
                out_scores_dir=root / "g_scores_r3",
                repo_root=REPO_ROOT,
            )
            on_adj = g_rep["batches"][0]["pairs"][0]["on_vs_adjacent_score_diff"]
            self.assertEqual(on_adj["status"], "adjacent_score_not_comparable")
            self.assertIn("row_collar_mismatch", on_adj["incomparable_reasons"])
            self.assertIsNone(on_adj["der_collar_diff_pp"])


if __name__ == "__main__":
    unittest.main()
