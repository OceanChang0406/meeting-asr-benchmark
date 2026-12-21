import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from scripts.export_deploy_bundle import export_deploy_bundle
from src.eval.metrics import (
    compute_cer,
    compute_cpcer,
    compute_der,
    load_turns_from_benchmark_json,
)
from src.eval.provenance import (
    BUNDLE_VERSION_FILE,
    collect_provenance,
    compute_config_sha256,
    resolve_git_provenance,
    verify_bundle_integrity,
)


class TestProvenanceAndCompatibility(unittest.TestCase):
    def test_non_object_metadata_and_symlink_root(self):
        from scripts.export_deploy_bundle import collect_bundle_paths
        from src.eval.provenance import verify_bundle_integrity

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = Path(__file__).resolve().parents[1]
            alias = root / "alias"
            alias.symlink_to(repo, target_is_directory=True)
            self.assertEqual([p.relative_to(alias) for p in collect_bundle_paths(alias)],
                             [p.relative_to(repo) for p in collect_bundle_paths(repo)])
            (root / BUNDLE_VERSION_FILE).write_text("[]")
            self.assertEqual(verify_bundle_integrity(root)["status"], "mismatch")

    def test_container_provenance_direct_script_without_pythonpath(self):
        from src.eval.provenance import verify_bundle_integrity

        script = Path(__file__).resolve().parents[1] / "deploy/cuda/write_provenance.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("fixture")
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            subprocess.run(
                [sys.executable, str(script), "--app-root", tmp, "--git-commit", "abc1234"],
                cwd=tmp, env=env, check=True,
            )
            self.assertEqual(verify_bundle_integrity(root)["status"], "verified")

    def test_build_arg_provenance_round_trip(self):
        from deploy.cuda.write_provenance import write_container_provenance
        from src.eval.provenance import verify_bundle_integrity

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            readme = root / "README.md"
            readme.write_text("original")
            with self.assertRaises(ValueError):
                write_container_provenance(root, git_commit="abc1234", git_dirty="unknown")
            self.assertTrue(write_container_provenance(root, git_commit="abc1234", git_dirty="false"))
            meta = (root / BUNDLE_VERSION_FILE).read_bytes()
            self.assertFalse(write_container_provenance(root, git_commit="other"))
            self.assertEqual((root / BUNDLE_VERSION_FILE).read_bytes(), meta)
            self.assertEqual(verify_bundle_integrity(root)["status"], "verified")
            self.assertEqual(json.loads(meta)["bundle_file_count"], 1)
            readme.write_text("changed")
            self.assertEqual(verify_bundle_integrity(root)["status"], "mismatch")

    @patch.dict(os.environ, {"HF_TOKEN": "hf_synthetic_test_only", "HF_HOME": "/Users/test-user/cache"})
    def test_collect_provenance_in_git_repo_and_config_hash(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audio = Path(tmpdir) / "sample.wav"
            audio.write_bytes(b"RIFFdemo")
            expected_audio_sha = hashlib.sha256(b"RIFFdemo").hexdigest()

            prov = collect_provenance(
                repo_root=Path(__file__).resolve().parent.parent,
                audio_path=audio,
                effective_config={"b": 2, "a": 1},
                model_revisions={"cohere": "rev1"},
                device="coreml",
            )
            self.assertEqual(prov["audio_sha256"], expected_audio_sha)
            self.assertEqual(
                prov["config_sha256"],
                compute_config_sha256({"a": 1, "b": 2}),
            )
            self.assertEqual(prov["effective_config"], {"a": 1, "b": 2})
            self.assertEqual(prov["model_revisions"], {"cohere": "rev1"})
            self.assertEqual(prov["device"], "coreml")
            self.assertRegex(prov["git_commit"] or "", r"^[0-9a-f]{40}$")
            self.assertIsInstance(prov["git_dirty"], bool)
            self.assertIn("python", prov["runtime_versions"])
            self.assertRegex(prov["benchmark_timestamp_utc"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

            # Ensure no secrets/tokens/personal paths leak into provenance
            serialized = json.dumps(prov)
            self.assertNotIn("hf_", serialized)
            self.assertNotIn("/Users/", serialized)

    def test_bundle_version_fallback_when_dot_git_absent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_root = Path(tmpdir) / "ASR"
            fake_root.mkdir()
            # No .git and no bundle metadata -> None
            commit, dirty = resolve_git_provenance(fake_root)
            self.assertIsNone(commit)
            self.assertIsNone(dirty)

            # With embedded .bundle_version.json -> resolved cleanly
            (fake_root / BUNDLE_VERSION_FILE).write_text(
                json.dumps({"git_commit": "abc1234", "git_dirty": False}),
                encoding="utf-8",
            )
            commit2, dirty2 = resolve_git_provenance(fake_root)
            self.assertEqual(commit2, "abc1234")
            self.assertFalse(dirty2)

            # Even when extracted inside a parent Git repo, read bundle metadata rather than parent HEAD
            parent_repo = Path(tmpdir) / "parent_git"
            parent_repo.mkdir()
            subprocess.run(["git", "init"], cwd=str(parent_repo), capture_output=True, check=True)
            subprocess.run(
                ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "--allow-empty", "-m", "init"],
                cwd=str(parent_repo),
                capture_output=True,
                check=True,
            )
            nested_bundle = parent_repo / "ASR"
            nested_bundle.mkdir()
            (nested_bundle / BUNDLE_VERSION_FILE).write_text(
                json.dumps({"git_commit": "deadbeef1234", "git_dirty": True}),
                encoding="utf-8",
            )
            commit3, dirty3 = resolve_git_provenance(nested_bundle)
            self.assertEqual(commit3, "deadbeef1234")
            self.assertTrue(dirty3)

    def test_importing_provenance_does_not_import_numpy_or_scipy(self):
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys; import src.eval.provenance; "
            "assert 'numpy' not in sys.modules and 'scipy' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": str(repo_root)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_export_deploy_bundle_embeds_bundle_version_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_tgz = Path(tmpdir) / "bundle.tar.gz"
            stats = export_deploy_bundle(out_tgz, repo_root=Path(__file__).resolve().parent.parent)
            with tarfile.open(out_tgz, "r:gz") as tf:
                names = tf.getnames()
                self.assertIn(f"ASR/{BUNDLE_VERSION_FILE}", names)
                member = tf.extractfile(f"ASR/{BUNDLE_VERSION_FILE}")
                assert member is not None
                meta = json.loads(member.read().decode("utf-8"))
                self.assertIn("git_commit", meta)
                self.assertIn("exported_at_utc", meta)
                self.assertRegex(meta.get("bundle_content_sha256") or "", r"^[0-9a-f]{64}$")
                self.assertEqual(meta["bundle_content_sha256"], stats["bundle_content_sha256"])
                self.assertEqual(meta["bundle_file_count"], stats["bundle_file_count"])

    def test_unpacked_bundle_integrity_verifies_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_tgz = Path(tmpdir) / "bundle.tar.gz"
            stats = export_deploy_bundle(out_tgz, repo_root=Path(__file__).resolve().parent.parent)
            unpack_dir = Path(tmpdir) / "unpacked"
            unpack_dir.mkdir()
            with tarfile.open(out_tgz, "r:gz") as tf:
                tf.extractall(unpack_dir, filter="data")
            bundle_root = unpack_dir / "ASR"

            ok = verify_bundle_integrity(bundle_root)
            self.assertEqual(ok["status"], "verified")
            self.assertEqual(ok["source"], "bundle")
            _, dirty_ok = resolve_git_provenance(bundle_root)
            self.assertEqual(dirty_ok, stats["git_dirty"])

            # Pin git_dirty=False in .bundle_version.json while keeping bundle_content_sha256 intact
            meta_path = bundle_root / BUNDLE_VERSION_FILE
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["git_dirty"] = False
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            _, dirty_clean = resolve_git_provenance(bundle_root)
            self.assertFalse(dirty_clean)

            prov_ok = collect_provenance(
                repo_root=bundle_root,
                audio_path=bundle_root / "README.md",
                effective_config={"max_chunks_per_batch": 16, "cuda_dtype": "bfloat16"},
            )
            self.assertEqual(prov_ok["bundle_integrity"], "verified")
            self.assertEqual(prov_ok["bundle_content_sha256"], ok["actual_sha256"])

            # Tamper with an allowlisted source file -> mismatch & git_dirty=True
            target = bundle_root / "src" / "eval" / "provenance.py"
            target.write_text(target.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
            bad = verify_bundle_integrity(bundle_root)
            self.assertEqual(bad["status"], "mismatch")
            _, dirty_bad = resolve_git_provenance(bundle_root)
            self.assertTrue(dirty_bad)

            # Legacy bundle without bundle_content_sha256 stays 'unknown' (not falsely rejected)
            meta_path.write_text(
                json.dumps({"git_commit": "abc1234", "git_dirty": False}),
                encoding="utf-8",
            )
            legacy = verify_bundle_integrity(bundle_root)
            self.assertEqual(legacy["status"], "unknown")

    def test_config_sha256_distinguishes_batch_size_and_cuda_dtype(self):
        base = {"backend": "cohere-2b-cuda-senko", "max_chunks_per_batch": 16, "cuda_dtype": "bfloat16"}
        self.assertNotEqual(
            compute_config_sha256(base),
            compute_config_sha256({**base, "max_chunks_per_batch": 46}),
        )
        self.assertNotEqual(
            compute_config_sha256(base),
            compute_config_sha256({**base, "cuda_dtype": "float16"}),
        )

    def test_legacy_prediction_json_without_provenance_remains_scorable(self):
        gt = {
            "turns": [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "你好世界"}]
        }
        legacy_pred = {
            "backend": "cohere-2b-senko",
            "turns": [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": "你好世界"}],
            "segments": [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": "你好世界"}],
        }
        ref_turns = load_turns_from_benchmark_json(gt)
        hyp_turns = load_turns_from_benchmark_json(legacy_pred)
        self.assertEqual(compute_cer("你好世界", hyp_turns[0]["text"])["cer"], 0.0)
        self.assertEqual(compute_cpcer(ref_turns, hyp_turns)["cpcer"], 0.0)
        self.assertEqual(compute_der(ref_turns, hyp_turns)["der"], 0.0)

    def test_effective_config_is_copied_and_null_revision_allowed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audio = Path(tmpdir) / "sample.wav"
            audio.write_bytes(b"RIFFdemo")
            cfg = {"backend": "cohere-2b-vllm-senko", "senko_mer_cos": 0.81}
            prov = collect_provenance(
                repo_root=Path(__file__).resolve().parent.parent,
                audio_path=audio,
                effective_config=cfg,
                model_revisions={"CohereLabs/cohere-transcribe-2.0-vllm": None},
                device="cuda",
            )
            cfg["backend"] = "mutated"
            self.assertEqual(prov["effective_config"]["backend"], "cohere-2b-vllm-senko")
            self.assertEqual(
                prov["config_sha256"],
                compute_config_sha256(prov["effective_config"]),
            )
            self.assertEqual(
                prov["model_revisions"],
                {"CohereLabs/cohere-transcribe-2.0-vllm": None},
            )

    def test_a02_config_sha256_distinguishes_concurrency_mode_level_and_requests(self):
        base = {
            "backend": "cohere-2b-vllm-senko",
            "concurrency": [1],
            "concurrency_mode": "asr-only",
            "requests_per_level": 32,
        }
        base_sha = compute_config_sha256(base)
        self.assertNotEqual(base_sha, compute_config_sha256({**base, "concurrency": [4]}))
        self.assertNotEqual(base_sha, compute_config_sha256({**base, "concurrency_mode": "end-to-end"}))
        self.assertNotEqual(base_sha, compute_config_sha256({**base, "requests_per_level": 64}))
        # Known vs unknown server revision kept distinct from alias/backend
        with tempfile.TemporaryDirectory() as tmpdir:
            audio = Path(tmpdir) / "sample.wav"
            audio.write_bytes(b"RIFFdemo")
            known = collect_provenance(
                repo_root=Path(__file__).resolve().parent.parent,
                audio_path=audio,
                effective_config=base,
                model_revisions={"CohereLabs/cohere-transcribe-2.0-vllm": "b" * 40},
            )
            unknown = collect_provenance(
                repo_root=Path(__file__).resolve().parent.parent,
                audio_path=audio,
                effective_config=base,
                model_revisions={"CohereLabs/cohere-transcribe-2.0-vllm": None},
            )
            self.assertEqual(known["model_revisions"]["CohereLabs/cohere-transcribe-2.0-vllm"], "b" * 40)
            self.assertIsNone(unknown["model_revisions"]["CohereLabs/cohere-transcribe-2.0-vllm"])

    def test_r1_05_server_provenance_capture_uses_running_container_and_marks_unknown(self):
        readme = (Path(__file__).resolve().parent.parent / "deploy" / "cuda" / "README.md").read_text(encoding="utf-8")
        sec = readme.split("### Server-Side Provenance Capture (A-02)")[1].split("### Segmented Execution Runbook")[0]
        block = sec.split("```bash\n")[1].split("\n```")[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            stub_bin = root / "bin"
            stub_bin.mkdir()
            docker_stub = stub_bin / "docker"
            docker_stub.write_text(
                """#!/usr/bin/env bash
set -eu
if [ "$1" = "inspect" ]; then
  if [ "$2" != "my-custom-vllm" ]; then exit 99; fi
  if echo "$4" | grep -q "Config.Image"; then
    echo '{"config_image":"myrepo/vllm:custom","args":["--model","cohere"]}'
  else
    echo 'sha256:deadbeef1234'
  fi
elif [ "$1" = "image" ] && [ "$2" = "inspect" ]; then
  if [ "$3" != "sha256:deadbeef1234" ]; then exit 98; fi
  echo '["myrepo/vllm@sha256:cafebabe5678"]'
else
  exit 97
fi
""",
                encoding="utf-8",
            )
            docker_stub.chmod(0o755)
            curl_stub = stub_bin / "curl"
            curl_stub.write_text(
                """#!/usr/bin/env bash
set -eu
if [ "$2" != "http://127.0.0.2:9001/v1/models" ]; then exit 96; fi
echo '{"data":[{"id":"cohere"}]}'
""",
                encoding="utf-8",
            )
            curl_stub.chmod(0o755)

            hf_home = root / "hf"
            snap_dir = hf_home / "hub" / "models--CohereLabs--cohere-transcribe-2.0-vllm" / "snapshots"
            (snap_dir / ("a" * 40)).mkdir(parents=True)
            (snap_dir / ("b" * 40)).mkdir(parents=True)

            # Scenario A: custom container + direct evidence -> captures exact running image digest & evidence.
            res_a = root / "res_a"
            env_a = {
                **os.environ,
                "PATH": f"{stub_bin}:{os.environ['PATH']}",
                "VLLM_CONTAINER_NAME": "my-custom-vllm",
                "VLLM_PROBE_HOST": "127.0.0.2",
                "VLLM_PORT": "9001",
                "HF_HOME": str(hf_home),
                "RESULT_DIR": str(res_a),
                "VLLM_WEIGHT_REVISION_EVIDENCE": "c" * 40,
            }
            subprocess.run(["bash", "-c", f"set -eu\n{block}"], env=env_a, check=True)
            self.assertEqual((res_a / "vllm_container_image_id.txt").read_text().strip(), "sha256:deadbeef1234")
            self.assertEqual(json.loads((res_a / "vllm_image_digests.json").read_text()), ["myrepo/vllm@sha256:cafebabe5678"])
            self.assertEqual(json.loads((res_a / "vllm_models.json").read_text()), {"data": [{"id": "cohere"}]})
            self.assertEqual((res_a / "vllm_weight_revision.txt").read_text().strip(), "c" * 40)

            # Scenario B: multiple snapshots in cache with NO direct evidence -> must record "unknown".
            res_b = root / "res_b"
            env_b = {k: v for k, v in env_a.items() if k != "VLLM_WEIGHT_REVISION_EVIDENCE"}
            env_b["RESULT_DIR"] = str(res_b)
            subprocess.run(["bash", "-c", f"set -eu\n{block}"], env=env_b, check=True)
            self.assertEqual((res_b / "vllm_weight_revision.txt").read_text().strip(), "unknown")
            self.assertTrue((res_b / "vllm_cache_snapshots_clue.txt").is_file())


if __name__ == "__main__":
    unittest.main()
