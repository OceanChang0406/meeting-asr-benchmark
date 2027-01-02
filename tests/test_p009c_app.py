"""Offline unit and integration tests for P-009C v0.1 local meeting transcriber."""

from __future__ import annotations

import errno
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave
from pathlib import Path
from unittest import mock

from scripts import transcribe_meeting
from src.app import SESSION_SCHEMA_VERSION
from src.app.display import format_display_text, resolve_s2tw_converter
from src.app.ingest import ingest_audio, is_canonical_pcm16_wav, sha256_file
from src.app.server import create_review_server
from src.app.session import (
    apply_client_update,
    assert_not_gt_path,
    build_session,
    compute_workload_stats,
    export_session,
    load_session,
    merge_speakers,
    reassign_turn_speaker,
    rename_speaker,
    revert_all_edits,
    save_session_atomic,
    set_turn_edited_text,
    unmerge_speaker,
    write_export,
)


def _write_sine_wav(path: Path, *, sr: int = 44100, channels: int = 2, duration: float = 0.6) -> None:
    import struct

    n_frames = int(sr * duration)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_frames):
            val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sr))
            frames.extend(struct.pack("<" + "h" * channels, *([val] * channels)))
        wf.writeframes(bytes(frames))


def _sample_benchmark_result() -> dict:
    return {
        "backend": "cohere-2b-senko",
        "audio_seconds": 12.5,
        "processing_seconds": 1.25,
        "setup_seconds": 0.5,
        "models": {"mlx-community/cohere-transcribe-2.0-6bit": "abc123", "senko": "0.2.2"},
        "senko_device_used": "coreml",
        "turns": [
            {"start": 0.5, "end": 3.25, "speaker": "SPEAKER_01", "text": "测试TCP/IP与123ms"},
            {"start": 4.0, "end": 6.5, "speaker": "SPEAKER_02", "text": "请看https://example.com/a_b"},
            {"start": 7.0, "end": 10.0, "speaker": "SPEAKER_03", "text": "确认议程"},
        ],
    }


def _sample_source_meta() -> dict:
    return {
        "input_filename": "demo.m4a",
        "input_sha256": "0" * 64,
        "input_format": "m4a",
        "wav_filename": "normalized_16k.wav",
        "wav_sha256": "1" * 64,
        "audio_seconds": 12.5,
        "sample_rate": 16000,
        "channels": 1,
        "sample_width_bytes": 2,
        "source_preserved_readonly": True,
    }


class TestIngest(unittest.TestCase):
    def test_wav_data_past_declared_riff_size_is_not_canonical(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short-riff.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes(4))
            # Declare the outer RIFF chunk to end just before the two samples.
            with path.open("r+b") as stream:
                stream.seek(4)
                stream.write((36).to_bytes(4, "little"))
            self.assertEqual(is_canonical_pcm16_wav(path), (False, 0.0))

    def test_canonical_import_without_ffmpeg(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"PATH": ""}):
            src, dst = Path(tmp) / "source.wav", Path(tmp) / "output.wav"
            _write_sine_wav(src, sr=16000, channels=1)
            meta = ingest_audio(src, dst)
            self.assertEqual(meta["wav_sha256"], sha256_file(src))
            self.assertEqual(src.read_bytes(), dst.read_bytes())
            _write_sine_wav(src)
            before = sha256_file(dst)
            with self.assertRaisesRegex(RuntimeError, "ffmpeg.*not found"):
                ingest_audio(src, dst, overwrite=True)
            self.assertEqual(sha256_file(dst), before)

    def test_rejects_missing_and_unsupported_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                ingest_audio(root / "missing.wav", root / "out.wav")
            bad = root / "notes.txt"
            bad.write_text("not audio", encoding="utf-8")
            with self.assertRaises(ValueError):
                ingest_audio(bad, root / "out.wav")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_ingests_m4a_and_mp3_and_preserves_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_wav = root / "stereo_44k.wav"
            _write_sine_wav(src_wav, sr=44100, channels=2, duration=0.5)
            for ext, codec in [(".m4a", ["-c:a", "aac"]), (".mp3", ["-c:a", "libmp3lame"])]:
                src = root / f"sample{ext}"
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src_wav), *codec, str(src)],
                    check=True,
                )
                before_sha = sha256_file(src)
                out_wav = root / f"norm_{ext.lstrip('.')}.wav"
                meta = ingest_audio(src, out_wav)
                self.assertEqual(sha256_file(src), before_sha)
                self.assertTrue(meta["source_preserved_readonly"])
                ok, dur = is_canonical_pcm16_wav(out_wav)
                self.assertTrue(ok)
                self.assertGreater(dur, 0.3)
                # Overwrite blocked by default
                with self.assertRaises(FileExistsError):
                    ingest_audio(src, out_wav, overwrite=False)
                # Same-path blocked
                with self.assertRaises(ValueError):
                    ingest_audio(src, src, overwrite=True)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_corrupt_audio_raises_runtime_error_without_leaving_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corrupt = root / "broken.mp3"
            corrupt.write_bytes(b"not a real mp3 stream")
            out_wav = root / "out.wav"
            with self.assertRaises(RuntimeError):
                ingest_audio(corrupt, out_wav)
            self.assertFalse(out_wav.exists())


class TestDisplayLayer(unittest.TestCase):
    def test_protects_spans_and_adds_cjk_ascii_spacing(self) -> None:
        raw = "请访问https://example.com/test?a=1,或寄user@example.com，查看/tmp/a_b/c.py、`Qwen3-ASR`、SPEAKER_01、TCP/IP和50%与12ms及星盾AI。"
        # Intentionally mutates lowercase/ASCII characters so any unmasked span fails immediately.
        def _mutating_conv(s: str) -> str:
            return (
                s.replace("请", "請")
                .replace("访", "訪")
                .replace("问", "問")
                .replace("与", "與")
                .replace("http", "MUTATED")
                .replace("example", "EX")
                .replace("Qwen", "QW")
                .replace("TCP", "TC")
                .replace("12ms", "99ms")
                .replace("星盾", "改寫盾")
            )

        res = format_display_text(
            raw,
            protected_terms=["星盾", "http"],
            converter_fn=_mutating_conv,
            converter_name="mock:s2tw",
        )
        disp = res["display"]
        self.assertEqual(res["status"], "converted")
        self.assertIn("https://example.com/test?a=1", disp)
        self.assertNotIn("MUTATED", disp)
        self.assertNotIn("EX.com", disp)
        self.assertIn("user@example.com", disp)
        self.assertIn("/tmp/a_b/c.py", disp)
        self.assertIn("`Qwen3-ASR`", disp)
        self.assertIn("SPEAKER_01", disp)
        self.assertIn("TCP/IP", disp)
        self.assertIn("50%", disp)
        self.assertIn("12ms", disp)
        self.assertIn("星盾 AI", disp)
        self.assertNotIn("改寫盾", disp)
        self.assertIn("請訪問 https://example.com/test?a=1,或寄 user@example.com", disp)
        self.assertIn("50% 與 12ms", disp)

    def test_protects_unicode_cjk_urls_and_paths(self) -> None:
        raw = "请打开https://example.com/测试文档，以及/tmp/测试文档/x.txt。另见~/工作/测试文档.md."
        def _cjk_conv(s: str) -> str:
            return s.replace("请", "請").replace("打开", "打開").replace("测试文档", "測試文檔").replace("工作", "工作改").replace("另见", "另見")

        res = format_display_text(raw, converter_fn=_cjk_conv, converter_name="mock:s2tw")
        disp = res["display"]
        self.assertIn("https://example.com/测试文档，", disp)
        self.assertIn("/tmp/测试文档/x.txt。", disp)
        self.assertIn("~/工作/测试文档.md.", disp)
        self.assertNotIn("測試文檔", disp)
        self.assertNotIn("工作改", disp)
        self.assertIn("請打開 https://example.com/测试文档", disp)

    def test_fallback_when_opencc_unavailable_and_single_probe_in_session(self) -> None:
        warn = "OpenCC s2tw unavailable; preserved original script (CJK/ASCII spacing still applied)"
        with mock.patch("src.app.display.resolve_s2tw_converter", return_value=(None, "fallback_original", warn)):
            res = format_display_text("简体测试TCP/IP")
            self.assertEqual(res["status"], "fallback_original")
            self.assertEqual(res["converter"], "fallback_original")
            self.assertIn("unavailable", res["warning"])
            self.assertIn("spacing still applied", res["warning"])
            self.assertEqual(res["display"], "简体测试 TCP/IP")

        with mock.patch("src.app.session.resolve_s2tw_converter", return_value=(None, "fallback_original", warn)) as probe:
            sess = build_session(
                benchmark_result=_sample_benchmark_result(),
                source_meta=_sample_source_meta(),
                settings={"backend": "cohere-2b-senko"},
            )
            self.assertEqual(probe.call_count, 1)
            self.assertEqual(sess["settings"]["display_status"], "fallback_original")

    def test_opencc_cli_strips_added_trailing_newline_and_uses_s2tw(self) -> None:
        seen_cmds: list[list[str]] = []

        def _fake_run(cmd, input="", stdout=None, stderr=None, text=True, check=False):
            seen_cmds.append(list(cmd))
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=input.replace("测", "測").replace("试", "試") + "\n",
                stderr="",
            )

        real_import = __import__

        def _block_opencc(name, *args, **kwargs):
            if name in ("opencc", "opencc_python_reimplemented"):
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        with (
            mock.patch("builtins.__import__", side_effect=_block_opencc),
            mock.patch("src.app.display.shutil.which", return_value="/usr/bin/opencc"),
            mock.patch("src.app.display.subprocess.run", side_effect=_fake_run),
        ):
            conv, cname, warn = resolve_s2tw_converter()
            self.assertIsNotNone(conv)
            self.assertEqual(cname, "opencc-cli:s2tw")
            self.assertIsNone(warn)
            self.assertEqual(conv("测试"), "測試")
            self.assertTrue(all("s2tw.json" in c and "s2twp.json" not in c for c in seen_cmds))


class TestSessionAndExports(unittest.TestCase):
    def _make_session(self) -> dict:
        return build_session(
            benchmark_result=_sample_benchmark_result(),
            source_meta=_sample_source_meta(),
            settings={"backend": "cohere-2b-senko", "transcript_mode": "verbatim", "allow_online": False},
            converter_fn=lambda s: s.replace("测试", "測試").replace("确认", "確認").replace("议程", "議程").replace("请", "請").replace("与", "與"),
            converter_name="mock:s2tw",
        )

    def test_schema_edits_merges_revert_and_immutability(self) -> None:
        sess = self._make_session()
        self.assertEqual(sess["schema_version"], SESSION_SCHEMA_VERSION)
        self.assertEqual(sess["turns"][0]["raw"], "测试TCP/IP与123ms")
        self.assertEqual(sess["turns"][0]["display"], "測試 TCP/IP 與 123ms")
        self.assertIsNone(sess["turns"][0]["edited"])

        # Non-destructive text edit, explicit deletion, reassign, rename, merge, unmerge
        set_turn_edited_text(sess, "t0000", "測試 TCP/IP 與 123ms（修）")
        set_turn_edited_text(sess, "t0001", "")
        reassign_turn_speaker(sess, "t0002", "SPEAKER_02")
        rename_speaker(sess, "SPEAKER_01", "主持")
        merge_speakers(sess, "SPEAKER_03", "SPEAKER_02")
        with self.assertRaises(ValueError):
            merge_speakers(sess, "SPEAKER_02", "SPEAKER_03")  # cycle blocked
        with self.assertRaises(ValueError):
            merge_speakers(sess, "SPEAKER_01", "SPEAKER_01")  # self-merge blocked

        stats = compute_workload_stats(sess)
        self.assertEqual(stats["text_edited_turns"], 1)
        self.assertEqual(stats["explicitly_deleted_turns"], 1)
        self.assertEqual(stats["speaker_reassigned_turns"], 1)
        self.assertEqual(stats["renamed_speakers"], 1)
        self.assertEqual(stats["merged_speakers"], 1)

        # Raw & original_speaker preserved
        self.assertEqual(sess["turns"][0]["raw"], "测试TCP/IP与123ms")
        self.assertEqual(sess["turns"][2]["original_speaker"], "SPEAKER_03")

        # Client immutability guard & duplicate turn ID rejection
        with self.assertRaises(ValueError):
            apply_client_update(sess, {"turns": [{"id": "t0000", "raw": "tampered"}] + sess["turns"][1:]})
        with self.assertRaises(ValueError):
            apply_client_update(sess, {"turns": [{"id": "t0000", "start": 99.0}] + sess["turns"][1:]})
        with self.assertRaises(ValueError):
            apply_client_update(sess, {"turns": [sess["turns"][0]] * len(sess["turns"])})

        # Valid speaker merge direction reversal (SPEAKER_03->SPEAKER_02 flipped to SPEAKER_02->SPEAKER_03)
        flipped_speakers = {
            sid: {"display_name": meta["display_name"], "merged_into": ("SPEAKER_03" if sid == "SPEAKER_02" else None)}
            for sid, meta in sess["speakers"].items()
        }
        flipped = apply_client_update(sess, {"speakers": flipped_speakers})
        self.assertEqual(flipped["speakers"]["SPEAKER_02"]["merged_into"], "SPEAKER_03")
        self.assertIsNone(flipped["speakers"]["SPEAKER_03"]["merged_into"])

        # Unmerge & revert_all restore original cleanly
        unmerge_speaker(sess, "SPEAKER_03")
        self.assertEqual(sess["speakers"]["SPEAKER_03"]["merged_into"], None)
        revert_all_edits(sess)
        self.assertTrue(all(t["edited"] is None and t["speaker_override"] is None for t in sess["turns"]))
        self.assertEqual(sess["turns"][2]["speaker"], "SPEAKER_03")

    def test_four_exporters_multiline_layer_speakers_and_gt_guard(self) -> None:
        sess = self._make_session()
        rename_speaker(sess, "SPEAKER_01", "甲方")
        set_turn_edited_text(sess, "t0000", "第一行\n\n第二行")
        set_turn_edited_text(sess, "t0001", "")  # explicit delete
        reassign_turn_speaker(sess, "t0002", "SPEAKER_02")
        merge_speakers(sess, "SPEAKER_03", "SPEAKER_01")

        txt = export_session(sess, layer="edited", fmt="txt")
        self.assertEqual(txt.splitlines(), ["甲方\u3000第一行 第二行", "SPEAKER_02\u3000確認議程"])

        md = export_session(sess, layer="edited", fmt="md")
        self.assertEqual(md, "00:00.50\u3000甲方\u3000第一行 第二行\n\n00:07.00\u3000SPEAKER_02\u3000確認議程\n")

        srt = export_session(sess, layer="edited", fmt="srt")
        srt_blocks = srt.strip().split("\n\n")
        self.assertEqual(len(srt_blocks), 2)
        self.assertIn("1\n00:00:00,500 --> 00:00:03,250\n甲方\u3000第一行 第二行", srt_blocks[0])
        self.assertIn("2\n00:00:07,000 --> 00:00:10,000\nSPEAKER_02\u3000確認議程", srt_blocks[1])

        # Raw and display layers preserve original_speaker (ignore rename/reassign/merge)
        raw_txt = export_session(sess, layer="raw", fmt="txt")
        self.assertIn("SPEAKER_01\u3000测试TCP/IP与123ms", raw_txt)
        self.assertIn("SPEAKER_03\u3000确认议程", raw_txt)
        disp_txt = export_session(sess, layer="display", fmt="txt")
        self.assertIn("SPEAKER_01\u3000測試 TCP/IP 與 123ms", disp_txt)
        self.assertIn("SPEAKER_03\u3000確認議程", disp_txt)
        self.assertNotIn("甲方", raw_txt)
        self.assertNotIn("甲方", disp_txt)

        # JSON always retains all three layers including explicitly deleted turn and literal newline edit
        exported_json = json.loads(export_session(sess, layer="raw", fmt="json"))
        self.assertEqual(exported_json["exported_layer"], "raw")
        self.assertEqual(exported_json["turns"][0]["edited"], "第一行\n\n第二行")
        self.assertEqual(exported_json["turns"][1]["edited"], "")
        self.assertEqual(exported_json["turns"][1]["raw"], "请看https://example.com/a_b")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_path in (
                root / "demo_gt.json",
                root / "sample_00_0000-0035_overlap_gt_final.json",
                root / "data" / "ground_truth" / "internal" / "meeting.json",
                root / "data" / "public" / "aishell4" / "gt" / "clip.json",
            ):
                with self.assertRaises(ValueError):
                    assert_not_gt_path(bad_path)
            target_gt = root / "real_gt_final.json"
            target_gt.write_text("{}", encoding="utf-8")
            link_path = root / "harmless_name.json"
            link_path.symlink_to(target_gt)
            with self.assertRaises(ValueError):
                save_session_atomic(sess, link_path)
            with self.assertRaises(ValueError):
                write_export(sess, root / "demo_gt_final.json", layer="edited", fmt="json")
            jpath = root / "meeting.edited.json"
            write_export(sess, jpath, layer="edited", fmt="json")
            reopened = load_session(jpath)
            self.assertEqual(reopened["turns"], sess["turns"])

    def test_rejects_multiline_speaker_names_and_validates_timeline_bounds(self) -> None:
        sess = self._make_session()
        with self.assertRaises(ValueError):
            rename_speaker(sess, "SPEAKER_01", "ab\n\ncd")
        with self.assertRaises(ValueError):
            apply_client_update(sess, {"speakers": {"SPEAKER_01": {"display_name": "ab\ncd", "merged_into": None}}})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_spk = json.loads(json.dumps(sess))
            bad_spk["speakers"]["SPEAKER_01"]["display_name"] = "ab\n\ncd"
            p1 = root / "bad_spk.json"
            p1.write_text(json.dumps(bad_spk), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_session(p1)

            bad_orig = json.loads(json.dumps(sess))
            bad_orig["turns"][0]["original_speaker"] = "SPK\n1"
            p2 = root / "bad_orig.json"
            p2.write_text(json.dumps(bad_orig), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_session(p2)

            bad_end = json.loads(json.dumps(sess))
            bad_end["source"]["audio_seconds"] = 1.0
            p3 = root / "bad_end.json"
            p3.write_text(json.dumps(bad_end), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_session(p3)

            bad_order = json.loads(json.dumps(sess))
            bad_order["turns"][0]["start"], bad_order["turns"][0]["end"] = 5.0, 6.0
            bad_order["turns"][1]["start"], bad_order["turns"][1]["end"] = 2.0, 4.0
            p4 = root / "bad_order.json"
            p4.write_text(json.dumps(bad_order), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_session(p4)

        # Valid overlapping turns (monotonic starts, overlapping intervals) must remain accepted.
        overlap_bench = _sample_benchmark_result()
        overlap_bench["turns"] = [
            {"start": 1.0, "end": 4.0, "speaker": "SPEAKER_01", "text": "a"},
            {"start": 2.0, "end": 5.0, "speaker": "SPEAKER_02", "text": "b"},
        ]
        overlap_sess = build_session(
            benchmark_result=overlap_bench,
            source_meta=_sample_source_meta(),
            settings={"backend": "cohere-2b-senko"},
            converter_fn=lambda s: s,
            converter_name="mock:s2tw",
        )
        self.assertEqual(len(overlap_sess["turns"]), 2)


class TestServerAndCLI(unittest.TestCase):
    def test_loopback_server_endpoints_and_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "norm.wav"
            _write_sine_wav(wav, sr=16000, channels=1, duration=1.0)
            sess_path = root / "session.json"
            sess = build_session(
                benchmark_result=_sample_benchmark_result(),
                source_meta=_sample_source_meta(),
                settings={"backend": "cohere-2b-senko"},
                converter_fn=lambda s: s,
                converter_name="mock:s2tw",
            )
            save_session_atomic(sess, sess_path)

            # Non-loopback rejected
            with self.assertRaises(ValueError):
                create_review_server(sess_path, wav, host="0.0.0.0", port=0)

            server = create_review_server(sess_path, wav, host="127.0.0.1", port=0)
            port = server.server_address[1]
            token = server.review_token
            auth_headers = {"Content-Type": "application/json", "X-Review-Token": token}
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # HTML page + DNS rebinding host block
                with urllib.request.urlopen(f"{base}/") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("text/html", resp.headers["Content-Type"])
                evil_host_req = urllib.request.Request(f"{base}/api/session", headers={"Host": "evil.example"})
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(evil_host_req)
                self.assertEqual(ctx.exception.code, 403)

                # HEAD /audio
                head_req = urllib.request.Request(f"{base}/audio", method="HEAD")
                with urllib.request.urlopen(head_req) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers["Accept-Ranges"], "bytes")
                    self.assertEqual(resp.headers["Cache-Control"], "no-store")
                    self.assertEqual(resp.read(), b"")

                # Audio Range request -> 206, suffix range -> exact tail bytes, invalid bytes=- -> 416
                req = urllib.request.Request(f"{base}/audio", headers={"Range": "bytes=0-1023"})
                with urllib.request.urlopen(req) as resp:
                    self.assertEqual(resp.status, 206)
                    self.assertEqual(resp.headers["Accept-Ranges"], "bytes")
                    self.assertEqual(resp.headers["Cache-Control"], "no-store")
                    self.assertEqual(len(resp.read()), 1024)

                wav_bytes = wav.read_bytes()
                suf_req = urllib.request.Request(f"{base}/audio", headers={"Range": "bytes=-100"})
                with urllib.request.urlopen(suf_req) as resp:
                    self.assertEqual(resp.status, 206)
                    self.assertEqual(resp.read(), wav_bytes[-100:])

                bad_rng_req = urllib.request.Request(f"{base}/audio", headers={"Range": "bytes=-"})
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_rng_req)
                self.assertEqual(ctx.exception.code, 416)

                # GET session
                with urllib.request.urlopen(f"{base}/api/session") as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["session"]["schema_version"], SESSION_SCHEMA_VERSION)

                # CSRF token, Origin, and Content-Type enforcement
                no_tok_req = urllib.request.Request(
                    f"{base}/api/revert-all",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(no_tok_req)
                self.assertEqual(ctx.exception.code, 403)

                bad_origin_req = urllib.request.Request(
                    f"{base}/api/revert-all",
                    data=b"{}",
                    headers={**auth_headers, "Origin": "https://evil.example"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_origin_req)
                self.assertEqual(ctx.exception.code, 403)

                bad_ct_req = urllib.request.Request(
                    f"{base}/api/revert-all",
                    data=b"{}",
                    headers={"Content-Type": "text/plain", "X-Review-Token": token},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_ct_req)
                self.assertEqual(ctx.exception.code, 415)

                # POST save length mismatch rejected
                payload = json.dumps({
                    "turns": [{"id": "t0000", "edited": "已修訂", "speaker_override": None}],
                }).encode("utf-8")
                bad_req = urllib.request.Request(
                    f"{base}/api/save",
                    data=payload,
                    headers=auth_headers,
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(ctx.exception.code, 400)

                good_turns = [{"id": t["id"], "edited": ("已修訂" if t["id"] == "t0000" else None), "speaker_override": None} for t in sess["turns"]]
                save_req = urllib.request.Request(
                    f"{base}/api/save",
                    data=json.dumps({"turns": good_turns}).encode("utf-8"),
                    headers=auth_headers,
                    method="POST",
                )
                with urllib.request.urlopen(save_req) as resp:
                    saved = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(saved["stats"]["text_edited_turns"], 1)
                # POST export all 4 formats
                for fmt in ("txt", "md", "srt", "json"):
                    exp_req = urllib.request.Request(
                        f"{base}/api/export",
                        data=json.dumps({"layer": "edited", "format": fmt}).encode("utf-8"),
                        headers=auth_headers,
                        method="POST",
                    )
                    with urllib.request.urlopen(exp_req) as resp:
                        exp = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(Path(exp["path"]).is_file())
                        self.assertGreater(exp["bytes"], 0)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_cli_run_versioned_wav_review_default_audio_and_inspect_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "in.wav"
            _write_sine_wav(wav, sr=16000, channels=1, duration=1.0)
            wav2 = root / "in2.wav"
            _write_sine_wav(wav2, sr=16000, channels=1, duration=0.5)
            bench_data = _sample_benchmark_result()
            bench_data["audio_seconds"] = 1.0
            bench_data["turns"] = [
                {"start": 0.0, "end": 0.3, "speaker": "SPEAKER_01", "text": "测试TCP/IP与123ms"},
                {"start": 0.3, "end": 0.6, "speaker": "SPEAKER_02", "text": "请看https://example.com/a_b"},
                {"start": 0.6, "end": 0.95, "speaker": "SPEAKER_03", "text": "确认议程"},
            ]
            bench = root / "bench.json"
            bench.write_text(json.dumps(bench_data), encoding="utf-8")
            bench2_data = dict(bench_data, audio_seconds=0.5, turns=[{"start": 0.0, "end": 0.45, "speaker": "SPEAKER_01", "text": "短音"}])
            bench2 = root / "bench2.json"
            bench2.write_text(json.dumps(bench2_data), encoding="utf-8")
            out_dir = root / "out"
            rc = transcribe_meeting.main([
                "run", str(wav), "--out-dir", str(out_dir), "--from-benchmark-json", str(bench),
            ])
            self.assertEqual(rc, 0)
            sess_path = out_dir / "session.json"
            orig_wav_sha = sha256_file(out_dir / "normalized_16k.wav")
            self.assertTrue(sess_path.is_file())

            # Same input + version tag reuses normalized_16k.wav without overwriting
            rc_v2 = transcribe_meeting.main([
                "run", str(wav), "--out-dir", str(out_dir), "--version-tag", "v2", "--from-benchmark-json", str(bench),
            ])
            self.assertEqual(rc_v2, 0)
            self.assertTrue((out_dir / "session_v2.json").is_file())
            self.assertEqual(sha256_file(out_dir / "normalized_16k.wav"), orig_wav_sha)

            # Different input + version tag writes normalized_16k_v3.wav and preserves v1 WAV
            rc_v3 = transcribe_meeting.main([
                "run", str(wav2), "--out-dir", str(out_dir), "--version-tag", "v3", "--from-benchmark-json", str(bench2),
            ])
            self.assertEqual(rc_v3, 0)
            self.assertTrue((out_dir / "normalized_16k_v3.wav").is_file())
            self.assertEqual(sha256_file(out_dir / "normalized_16k.wav"), orig_wav_sha)

            # Default --audio resolution and SHA-256 tamper rejection
            resolved = transcribe_meeting.resolve_review_audio_path(sess_path, None)
            self.assertEqual(resolved, (out_dir / "normalized_16k.wav").resolve())
            with self.assertRaises(ValueError):
                transcribe_meeting.resolve_review_audio_path(sess_path, out_dir / "normalized_16k_v3.wav")

            self.assertEqual(transcribe_meeting.main(["inspect", str(sess_path)]), 0)
            exp_dir = root / "exports"
            self.assertEqual(
                transcribe_meeting.main(["export", str(sess_path), "--layer", "edited", "--out-dir", str(exp_dir)]),
                0,
            )
            for ext in ("txt", "md", "srt", "json"):
                self.assertTrue((exp_dir / f"session.edited.{ext}").is_file())

    def test_app_modules_do_not_import_mlx_on_import(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo_root)
        code = (
            "import sys; "
            "import src.app, src.app.ingest, src.app.display, src.app.session, src.app.server, scripts.transcribe_meeting; "
            "assert not any(m == 'mlx' or m.startswith('mlx.') for m in sys.modules)"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(repo_root), env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_shared_wav_overwrite_guard_atomic_failure_and_replay_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_a = root / "a.wav"
            wav_b = root / "b.wav"
            _write_sine_wav(wav_a, sr=16000, channels=1, duration=1.0)
            # Build a different 1.0s WAV (different header/amplitude -> different SHA-256).
            import struct

            with wave.open(str(wav_b), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                frames = bytearray()
                for i in range(16000):
                    val = int(9000 * math.sin(2.0 * math.pi * 660.0 * i / 16000))
                    frames.extend(struct.pack("<h", val))
                wf.writeframes(bytes(frames))

            bench_ok = root / "bench_ok.json"
            bench_ok.write_text(
                json.dumps({
                    "backend": "cohere-2b-senko",
                    "transcript_mode": "clean",
                    "senko_mer_cos": 0.62,
                    "audio_seconds": 1.0,
                    "turns": [{"start": 0.1, "end": 0.9, "speaker": "SPEAKER_01", "text": "ok"}],
                }),
                encoding="utf-8",
            )
            out_dir = root / "out"
            self.assertEqual(
                transcribe_meeting.main(["run", str(wav_a), "--out-dir", str(out_dir), "--from-benchmark-json", str(bench_ok)]),
                0,
            )
            s1 = load_session(out_dir / "session.json")
            self.assertEqual(s1["settings"]["transcript_mode"], "clean")
            self.assertEqual(s1["settings"]["senko_mer_cos"], 0.62)
            self.assertEqual(s1["settings"]["replay_audio_verification"], "unverified_missing_audio_sha256")
            self.assertIsNone(s1["settings"]["senko_segments"])

            # Create v2 sharing normalized_16k.wav with wav_a
            self.assertEqual(
                transcribe_meeting.main([
                    "run", str(wav_a), "--out-dir", str(out_dir), "--version-tag", "v2", "--from-benchmark-json", str(bench_ok),
                ]),
                0,
            )
            base_wav_sha = sha256_file(out_dir / "normalized_16k.wav")

            # C-R1-01: Replacing shared base WAV with wav_b using --overwrite MUST be refused, preserving v2.
            self.assertNotEqual(
                transcribe_meeting.main([
                    "run", str(wav_b), "--out-dir", str(out_dir), "--overwrite", "--from-benchmark-json", str(bench_ok),
                ]),
                0,
            )
            self.assertEqual(sha256_file(out_dir / "normalized_16k.wav"), base_wav_sha)
            self.assertEqual(
                transcribe_meeting.resolve_review_audio_path(out_dir / "session_v2.json", None),
                (out_dir / "normalized_16k.wav").resolve(),
            )

            # C-R1-01: Failed replay with empty JSON leaves ZERO leftovers and allows direct retry.
            empty_json = root / "empty.json"
            empty_json.write_text("{}", encoding="utf-8")
            fresh_dir = root / "fresh"
            self.assertNotEqual(
                transcribe_meeting.main(["run", str(wav_a), "--out-dir", str(fresh_dir), "--from-benchmark-json", str(empty_json)]),
                0,
            )
            self.assertFalse(fresh_dir.exists())
            self.assertEqual(
                transcribe_meeting.main(["run", str(wav_a), "--out-dir", str(fresh_dir), "--from-benchmark-json", str(bench_ok)]),
                0,
            )

            # C-R1-02: 1s WAV with 0-3s turn JSON MUST fail without leaving files.
            long_json = root / "long.json"
            long_json.write_text(
                json.dumps({"turns": [{"start": 0.0, "end": 3.0, "speaker": "SPEAKER_01", "text": "too long"}]}),
                encoding="utf-8",
            )
            bad_dur_dir = root / "bad_dur"
            self.assertNotEqual(
                transcribe_meeting.main(["run", str(wav_a), "--out-dir", str(bad_dur_dir), "--from-benchmark-json", str(long_json)]),
                0,
            )
            self.assertFalse(bad_dur_dir.exists())

            # C-R1-02: Same-length different-content WAV with mismatched provenance.audio_sha256 MUST fail.
            sha_json = root / "sha_mismatch.json"
            sha_json.write_text(
                json.dumps({
                    "audio_seconds": 1.0,
                    "provenance": {"audio_sha256": sha256_file(wav_b)},
                    "turns": [{"start": 0.1, "end": 0.9, "speaker": "SPEAKER_01", "text": "mismatch"}],
                }),
                encoding="utf-8",
            )
            mismatch_dir = root / "mismatch"
            self.assertNotEqual(
                transcribe_meeting.main(["run", str(wav_a), "--out-dir", str(mismatch_dir), "--from-benchmark-json", str(sha_json)]),
                0,
            )
            self.assertFalse(mismatch_dir.exists())

    def test_final_wav_cannot_replace_input_even_with_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "normalized_16k.wav"
            _write_sine_wav(audio, sr=8000)
            before = sha256_file(audio)
            bench = root / "b.json"
            bench.write_text('{"turns":[]}')
            alias = root / "alias.wav"
            alias.symlink_to(audio)
            for src in (audio, alias):
                with self.subTest(src=src.name):
                    self.assertNotEqual(transcribe_meeting.main([
                        "run", str(src), "--out-dir", tmp, "--overwrite",
                        "--from-benchmark-json", str(bench),
                    ]), 0)
                    self.assertEqual(sha256_file(audio), before)
                    self.assertFalse((root / "session.json").exists())

    def test_hardlink_fallback_rolls_back_and_does_not_mask_disk_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            audio, bench, out = root / "source.wav", root / "b.json", root / "out"
            bench.write_text('{"turns":[{"speaker":"A","start":0,"end":0.2,"text":"test"}]}')
            args = ["run", str(audio), "--out-dir", str(out), "--from-benchmark-json", str(bench), "--overwrite"]
            _write_sine_wav(audio, sr=16000, channels=1)
            self.assertEqual(transcribe_meeting.main(args), 0)
            before = {p.name: sha256_file(p) for p in out.iterdir()}
            _write_sine_wav(audio, sr=16000, channels=1, duration=1.0)
            replace = os.replace

            def fail_last(src, dst):
                if Path(dst) == out / "session.json":
                    raise OSError("simulated final move failure")
                return replace(src, dst)

            with mock.patch.object(os, "link", side_effect=OSError(errno.ENOTSUP, "Operation not supported")), \
                    mock.patch.object(shutil, "copy2", wraps=shutil.copy2) as backup, \
                    mock.patch.object(os, "replace", side_effect=fail_last):
                self.assertNotEqual(transcribe_meeting.main(args), 0)
                self.assertEqual(backup.call_count, 2)
            self.assertEqual({p.name: sha256_file(p) for p in out.iterdir()}, before)
            with mock.patch.object(os, "link", side_effect=OSError(errno.ENOSPC, "disk full")), \
                    mock.patch.object(shutil, "copy2") as backup:
                self.assertNotEqual(transcribe_meeting.main(args), 0)
                backup.assert_not_called()
            self.assertEqual({p.name: sha256_file(p) for p in out.iterdir()}, before)

    def test_final_move_failure_restores_old_files_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out = root / "out"
            audio = root / "in.wav"
            bench = root / "b.json"
            bench.write_text('{"turns":[{"speaker":"A","start":0,"end":0.2,"text":"test"}]}')
            args = ["run", str(audio), "--out-dir", str(out), "--from-benchmark-json", str(bench)]
            dest = out / "session.json"
            replace = os.replace

            def fail_last(src, dst):
                if Path(dst) == dest:
                    raise OSError("simulated last move failure")
                return replace(src, dst)

            _write_sine_wav(audio, sr=16000, channels=1)
            dest.mkdir(parents=True)
            self.assertNotEqual(transcribe_meeting.main(args + ["--overwrite"]), 0)
            self.assertEqual(list(out.iterdir()), [dest])
            dest.rmdir()
            out.rmdir()
            with mock.patch.object(os, "replace", side_effect=fail_last):
                self.assertNotEqual(transcribe_meeting.main(args), 0)
            self.assertFalse(out.exists())
            self.assertEqual(transcribe_meeting.main(args), 0)
            before = {p.name: sha256_file(p) for p in out.iterdir()}
            _write_sine_wav(audio, sr=16000, channels=1, duration=1.0)
            with mock.patch.object(os, "replace", side_effect=fail_last):
                self.assertNotEqual(transcribe_meeting.main(args + ["--overwrite"]), 0)
            self.assertEqual({p.name: sha256_file(p) for p in out.iterdir()}, before)
            transcribe_meeting.resolve_review_audio_path(dest, None)
            self.assertEqual(transcribe_meeting.main(args + ["--overwrite"]), 0)
            self.assertEqual(load_session(dest)["source"]["input_sha256"], sha256_file(audio))

    def test_replay_retains_segment_mode_or_explicit_setting(self):
        for fields, expected in [
            ({}, None), ({"senko_segments_mode": "merged"}, "merged"),
            ({"senko_segments_mode": "raw"}, "raw"),
            ({"senko_segments": "raw", "senko_segments_mode": "merged"}, "raw"),
            ({"provenance": {"effective_config": {"senko_segments": "merged"}}}, "merged"),
        ]:
            with self.subTest(fields=fields):
                settings, _ = transcribe_meeting._build_replay_settings_and_provenance(
                    {"turns": [], **fields}, {"audio_seconds": 1.0}
                )
                self.assertEqual(settings["senko_segments"], expected)


if __name__ == "__main__":
    unittest.main()
