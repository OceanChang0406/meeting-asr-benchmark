import fnmatch
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import yaml

from deploy.cuda.write_provenance import write_container_provenance
from scripts.export_deploy_bundle import collect_bundle_paths, export_deploy_bundle
from src.alignment.aligner import align_words_to_turns
from src.asr.cohere_vllm import extract_transformers_words, transcribe_cohere_transformers_cuda
from src.eval.provenance import BUNDLE_VERSION_FILE, resolve_git_provenance

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_DOCKERFILE_INSTRUCTIONS = frozenset(
    {"FROM", "ARG", "ENV", "RUN", "COPY", "ADD", "WORKDIR", "CMD", "ENTRYPOINT", "EXPOSE", "LABEL", "USER", "VOLUME"}
)


def _parse_dockerfile_logical_instructions(text: str) -> list[str]:
    """Minimal Dockerfile line-continuation parser validating instruction keywords."""
    logical_lines: list[str] = []
    buf = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if buf and stripped.startswith("#"):
            continue
        if raw.rstrip().endswith("\\"):
            buf += raw.rstrip()[:-1] + " "
            continue
        line = (buf + raw).strip()
        buf = ""
        if line:
            logical_lines.append(line)
    if buf.strip():
        logical_lines.append(buf.strip())

    instructions: list[str] = []
    for line in logical_lines:
        kw = line.split(None, 1)[0].upper()
        if kw not in VALID_DOCKERFILE_INSTRUCTIONS:
            raise ValueError(f"Invalid Dockerfile instruction: {line!r}")
        instructions.append(kw)
    return instructions


def _matches_dockerignore(rel_posix: str, rules: list[str]) -> bool:
    """Evaluate .dockerignore rules in order (including * and ! negations)."""
    ignored = False
    clean_rel = rel_posix.strip("/")
    parts = clean_rel.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for raw in rules:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        pat = (line[1:] if neg else line).strip().strip("/")
        if not pat:
            continue
        matched = False
        if neg:
            matched = fnmatch.fnmatchcase(clean_rel, pat)
        else:
            matched = any(fnmatch.fnmatchcase(pref, pat) for pref in prefixes)
        if matched:
            ignored = not neg
    return ignored


from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class _FakeTensorDict(dict):
    def to(self, *args, **kwargs):
        return self


class TestCudaP0Fixes(unittest.TestCase):
    def test_extract_transformers_words_official_chunks_format(self):
        official = [
            {
                "chunks": [
                    {"text": "測", "timestamp": (0.10, 0.30)},
                    {"text": "試", "timestamp": (0.32, 0.55)},
                    {"text": "無效", "timestamp": (None, 0.70)},
                    {"text": "缺失", "timestamp": None},
                ]
            }
        ]
        words = extract_transformers_words(official)
        self.assertEqual(
            words,
            [
                {"text": "測", "start": 0.1, "end": 0.3},
                {"text": "試", "start": 0.32, "end": 0.55},
            ],
        )
        aligned = align_words_to_turns(
            words,
            [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}],
        )
        self.assertEqual(aligned["turns"][0]["text"], "測試")

    def test_transcribe_cohere_transformers_cuda_calls_official_signature(self):
        fake_torch = SimpleNamespace(inference_mode=MagicMock(return_value=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False)))
        fake_model = MagicMock()
        fake_model.device = "cuda:0"
        fake_model.dtype = "bfloat16"
        fake_model.generate.return_value = SimpleNamespace(
            sequences="SEQ",
            alignment_logits="LOGITS",
        )

        fake_processor = MagicMock()
        fake_processor.apply_transcription_request.return_value = _FakeTensorDict(
            {"input_features": "FEAT", "attention_mask": "MASK", "audio_chunk_index": [0, 0]}
        )
        fake_processor.decode.return_value = ["你好世界"]
        fake_processor.align_word_timestamps.return_value = [
            {
                "chunks": [
                    {"text": "你好", "timestamp": (0.1, 0.4)},
                    {"text": "世界", "timestamp": (0.45, 0.9)},
                ]
            }
        ]

        with patch.dict(sys.modules, {"torch": fake_torch}):
            out = transcribe_cohere_transformers_cuda(
                fake_processor,
                fake_model,
                Path("dummy.wav"),
                transcript_mode="clean",
                language="zh",
            )

        fake_processor.decode.assert_called_once_with(
            "SEQ",
            skip_special_tokens=True,
            audio_chunk_index=[0, 0],
        )
        fake_processor.align_word_timestamps.assert_called_once_with(
            ["你好世界"],
            "LOGITS",
            "MASK",
            language="zh",
            audio_chunk_index=[0, 0],
        )
        self.assertEqual(out["text"], "你好世界")
        self.assertEqual(len(out["words"]), 2)
        self.assertEqual(out["words"][1], {"text": "世界", "start": 0.45, "end": 0.9})

    def test_dockerignore_and_dockerfile_isolation(self):
        ignore_rules = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        self.assertEqual(ignore_rules[0].strip(), "*")

        # Synthetic broken multiline RUN must be rejected by strict parser
        with self.assertRaises(ValueError):
            _parse_dockerfile_logical_instructions("FROM ubuntu:22.04\nRUN python -c '\nimport json\n'\n")

        dockerfile = (REPO_ROOT / "deploy/cuda/Dockerfile").read_text(encoding="utf-8")
        parsed_instructions = _parse_dockerfile_logical_instructions(dockerfile)
        self.assertIn("FROM", parsed_instructions)
        self.assertNotIn("COPY . /app", dockerfile)
        self.assertIn("COPY src /app/src", dockerfile)
        self.assertIn("COPY docs /app/docs", dockerfile)
        self.assertIn("COPY data/public/aishell4/manifest.json /app/data/public/aishell4/manifest.json", dockerfile)
        self.assertIn(".env.example", dockerfile)
        self.assertIn(".bundle_version.jso[n]", dockerfile)
        self.assertIn("deploy/cuda/write_provenance.py", dockerfile)
        self.assertIn('ARG GIT_COMMIT=""', dockerfile)
        self.assertIn('"senko[nvidia] @ git+https://github.com/narcotic-sh/senko.git"', dockerfile)
        self.assertIn('CMD ["python", "deploy/cuda/check_env.py"]', dockerfile)
        self.assertNotIn("ENTRYPOINT", dockerfile)

        # Every approved tracked file + .bundle_version.json must pass .dockerignore allowlist
        approved_paths = [p.relative_to(REPO_ROOT).as_posix() for p in collect_bundle_paths(REPO_ROOT)]
        approved_paths.append(BUNDLE_VERSION_FILE)
        for rel in approved_paths:
            self.assertFalse(
                _matches_dockerignore(rel, ignore_rules),
                msg=f"Approved path unexpectedly ignored by .dockerignore: {rel}",
            )

        # Untracked, nested, generic-named, and sensitive counterexamples must all be excluded
        for blocked in (
            "scripts/private-notes.txt",
            "scripts/.env",
            "scripts/cache/local.wav",
            "configs/dev.yaml",
            "src/asr/untracked.py",
            ".agent/status.md",
            ".git/HEAD",
            ".env",
            ".env.local",
            "data/audio/internal.wav",
        ):
            self.assertTrue(
                _matches_dockerignore(blocked, ignore_rules),
                msg=f"Unapproved path was NOT ignored by .dockerignore: {blocked}",
            )

        # Verify every non-optional Dockerfile COPY source exists in both REPO_ROOT and extracted bundle
        copy_sources: list[str] = []
        for raw_line in dockerfile.splitlines():
            line = raw_line.strip()
            if not line.startswith("COPY ") or "--from=" in line:
                continue
            tokens = line.split()[1:-1]
            for tok in tokens:
                if tok == ".bundle_version.jso[n]":
                    continue
                copy_sources.append(tok)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_tgz = Path(tmpdir) / "ctx_bundle.tar.gz"
            export_deploy_bundle(out_tgz, repo_root=REPO_ROOT)
            extract_dir = Path(tmpdir) / "extracted"
            extract_dir.mkdir()
            with tarfile.open(out_tgz, "r:gz") as tf:
                tf.extractall(extract_dir, filter="data")
            bundle_root = extract_dir / "ASR"
            self.assertTrue((bundle_root / ".bundle_version.json").is_file())
            for src_rel in copy_sources:
                self.assertTrue((REPO_ROOT / src_rel).exists(), msg=f"Missing in checkout: {src_rel}")
                self.assertTrue((bundle_root / src_rel).exists(), msg=f"Missing in bundle: {src_rel}")

    def test_write_container_provenance_three_modes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) Extracted bundle metadata already present -> preserved even if build args passed
            app_bundle = Path(tmpdir) / "app_bundle"
            app_bundle.mkdir()
            (app_bundle / BUNDLE_VERSION_FILE).write_text(
                json.dumps({"git_commit": "1" * 40, "git_dirty": False}),
                encoding="utf-8",
            )
            wrote1 = write_container_provenance(app_bundle, git_commit="2" * 40, git_dirty="true")
            self.assertFalse(wrote1)
            self.assertEqual(resolve_git_provenance(app_bundle), ("1" * 40, False))

            # 2) Build args only -> writes .bundle_version.json with exact commit and dirty flag
            app_args = Path(tmpdir) / "app_args"
            app_args.mkdir()
            wrote2 = write_container_provenance(app_args, git_commit="a" * 40, git_dirty="true")
            self.assertTrue(wrote2)
            self.assertEqual(resolve_git_provenance(app_args), ("a" * 40, True))

            # 3) No bundle metadata and empty build args -> does not forge SHA
            app_empty = Path(tmpdir) / "app_empty"
            app_empty.mkdir()
            wrote3 = write_container_provenance(app_empty, git_commit="", git_dirty="")
            self.assertFalse(wrote3)
            self.assertFalse((app_empty / BUNDLE_VERSION_FILE).exists())
            self.assertEqual(resolve_git_provenance(app_empty), (None, None))

    def test_export_deploy_bundle_excludes_private_data_and_sanitizes_tar_headers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_tgz = Path(tmpdir) / "bundle.tar.gz"
            stats = export_deploy_bundle(out_tgz, repo_root=REPO_ROOT)
            self.assertGreater(stats["file_count"], 10)
            with tarfile.open(out_tgz, "r:gz") as tf:
                names = tf.getnames()
                for member in tf.getmembers():
                    self.assertEqual(member.uid, 0)
                    self.assertEqual(member.gid, 0)
                    self.assertEqual(member.uname, "")
                    self.assertEqual(member.gname, "")
            self.assertIn("ASR/src/asr/cohere_vllm.py", names)
            self.assertIn("ASR/scripts/gpu_benchmark.py", names)
            self.assertIn("ASR/data/public/aishell4/manifest.json", names)
            self.assertIn("ASR/.env.example", names)
            self.assertIn("ASR/.bundle_version.json", names)
            for name in names:
                self.assertNotIn("data/audio/", name)
                self.assertNotIn("data/ground_truth/", name)
                self.assertNotIn("data/results/", name)
                self.assertNotIn(".venv/", name)
                self.assertNotIn(".git/", name)
                self.assertNotIn(".agent/", name)
                if name != "ASR/.env.example":
                    self.assertNotIn(".env", name)

            # Non-Git directory must fail closed
            non_git = Path(tmpdir) / "non_git"
            non_git.mkdir()
            with self.assertRaises(RuntimeError):
                export_deploy_bundle(Path(tmpdir) / "should_fail.tar.gz", repo_root=non_git)

            # Verify tracked-intersection allowlist, untracked/private/symlink exclusion, and dirty flag
            fake_repo = Path(tmpdir) / "fake_repo"
            (fake_repo / "src").mkdir(parents=True)
            (fake_repo / "scripts").mkdir(parents=True)
            (fake_repo / "data/audio").mkdir(parents=True)
            (fake_repo / "data/public/aishell4").mkdir(parents=True)
            (fake_repo / ".agent").mkdir(parents=True)
            (fake_repo / "ext_target").mkdir(parents=True)
            (fake_repo / "ext_target/ok.py").write_text("y = 2\n", encoding="utf-8")
            (fake_repo / "README.md").write_text("demo\n", encoding="utf-8")
            (fake_repo / ".env.example").write_text("HF_HUB_DISABLE_TELEMETRY=1\n", encoding="utf-8")
            (fake_repo / "src/mod.py").write_text("x = 1\n", encoding="utf-8")
            (fake_repo / "src/secret.env").write_text("TOKEN=1\n", encoding="utf-8")
            (fake_repo / "data/public/aishell4/manifest.json").write_text("{}\n", encoding="utf-8")
            (fake_repo / "src/link_file.py").symlink_to(fake_repo / "README.md")
            # Untracked sensitive/private counterexamples
            (fake_repo / "scripts/private-notes.txt").write_text("internal note\n", encoding="utf-8")
            (fake_repo / ".env").write_text("HF_TOKEN=secret\n", encoding="utf-8")
            (fake_repo / ".env.local").write_text("LOCAL=1\n", encoding="utf-8")
            (fake_repo / ".agent/status.md").write_text("handoff\n", encoding="utf-8")
            (fake_repo / "data/audio/internal.wav").write_bytes(b"RIFF")

            subprocess.run(["git", "init"], cwd=str(fake_repo), capture_output=True, check=True)
            # Track a symlinked parent dir via index entry (simulate parent symlink dir on disk)
            (fake_repo / "src/real_sub").mkdir()
            (fake_repo / "src/real_sub/in_sub.py").write_text("z = 3\n", encoding="utf-8")
            subprocess.run(
                [
                    "git",
                    "add",
                    "README.md",
                    ".env.example",
                    "src/mod.py",
                    "src/secret.env",
                    "src/link_file.py",
                    "src/real_sub/in_sub.py",
                    "data/public/aishell4/manifest.json",
                ],
                cwd=str(fake_repo),
                capture_output=True,
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.com",
                    "commit",
                    "-m",
                    "init",
                ],
                cwd=str(fake_repo),
                capture_output=True,
                check=True,
            )
            # Replace src/real_sub with a symlink after commit to test parent-dir symlink rejection
            (fake_repo / "src/real_sub/in_sub.py").unlink()
            (fake_repo / "src/real_sub").rmdir()
            (fake_repo / "src/real_sub").symlink_to(fake_repo / "ext_target")

            fake_tgz = Path(tmpdir) / "fake_bundle.tar.gz"
            fake_stats = export_deploy_bundle(fake_tgz, repo_root=fake_repo)
            self.assertTrue(fake_stats["git_dirty"])
            with tarfile.open(fake_tgz, "r:gz") as tf:
                fake_names = tf.getnames()
                meta = json.loads(tf.extractfile("ASR/.bundle_version.json").read().decode("utf-8"))
            self.assertIn("ASR/src/mod.py", fake_names)
            self.assertIn("ASR/.env.example", fake_names)
            self.assertNotIn("ASR/scripts/private-notes.txt", fake_names)
            self.assertNotIn("ASR/.env", fake_names)
            self.assertNotIn("ASR/.env.local", fake_names)
            self.assertNotIn("ASR/.agent/status.md", fake_names)
            self.assertNotIn("ASR/src/link_file.py", fake_names)
            self.assertNotIn("ASR/src/real_sub/in_sub.py", fake_names)
            self.assertNotIn("ASR/src/secret.env", fake_names)
            self.assertNotIn("ASR/data/audio/internal.wav", fake_names)
            self.assertRegex(meta["git_commit"], r"^[0-9a-f]{40}$")

    def test_colab_notebook_has_loader_cell(self):
        nb = json.loads((REPO_ROOT / "deploy/cuda/colab_l4_benchmark.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("asr_deploy_bundle.tar.gz", joined)
        self.assertIn("ASR_REPO_URL", joined)
        self.assertIn("if not uploaded:", joined)

    def test_colab_notebook_quotes_version_specs_and_fails_fast(self):
        nb = json.loads((REPO_ROOT / "deploy/cuda/colab_l4_benchmark.ipynb").read_text(encoding="utf-8"))
        code_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
        joined = "\n".join(code_cells)
        self.assertIn('"accelerate>=1.0"', joined)
        self.assertIn('"pyannote-audio>=4.0"', joined)
        self.assertIn('"senko[nvidia] @ git+https://github.com/narcotic-sh/senko.git"', joined)
        self.assertIn("deploy/cuda/check_env.py --require-cuda --out /content/env_check.json", joined)
        self.assertLess(
            joined.index("deploy/cuda/check_env.py --require-cuda"),
            joined.index("scripts/prepare_aishell4.py"),
        )
        self.assertLess(
            joined.index("deploy/cuda/check_env.py --require-cuda"),
            joined.index("scripts/gpu_benchmark.py"),
        )
        cuda_readme = (REPO_ROOT / "deploy/cuda/README.md").read_text(encoding="utf-8")
        self.assertIn('"senko[nvidia] @ git+https://github.com/narcotic-sh/senko.git"', cuda_readme)

        # Ensure no unquoted >= or <= appears inside any pip install command in deploy/
        import re

        sources_to_check: list[tuple[str, str]] = [("colab_l4_benchmark.ipynb", joined)]
        for path in sorted((REPO_ROOT / "deploy").rglob("*")):
            if path.is_file() and (path.suffix in {".sh", ".py"} or path.name == "Dockerfile"):
                sources_to_check.append((str(path.relative_to(REPO_ROOT)), path.read_text(encoding="utf-8")))

        for label, text in sources_to_check:
            for line in text.splitlines():
                if "pip install" in line:
                    stripped = re.sub(r'"[^"]*"|\'[^\']*\'', "", line)
                    self.assertNotRegex(
                        stripped,
                        r"[<>]=",
                        msg=f"Unquoted version operator in {label}: {line}",
                    )

        bash_cells = [src for src in code_cells if src.lstrip().startswith("%%bash")]
        self.assertGreaterEqual(len(bash_cells), 4)
        for src in bash_cells:
            self.assertIn("set -euo pipefail", src)

    def test_ci_workflow_checks_each_shell_script_individually_and_propagates_failure(self):
        ci_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        ci_data = yaml.safe_load(ci_text)
        steps = ci_data["jobs"]["unit-tests"]["steps"]
        shell_run = "\n".join(s.get("run", "") for s in steps if isinstance(s, dict))
        self.assertNotIn("bash -n deploy/cuda/run_gputw_benchmark.sh deploy/cuda/start_vllm_cohere.sh", shell_run)
        self.assertIn('for sh_script in deploy/cuda/run_gputw_benchmark.sh deploy/cuda/start_vllm_cohere.sh', shell_run)
        self.assertIn('bash -n "$sh_script"', shell_run)

        with tempfile.TemporaryDirectory() as tmpdir:
            s1 = Path(tmpdir) / "run_gputw_benchmark.sh"
            s2 = Path(tmpdir) / "start_vllm_cohere.sh"
            s1.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
            s2.write_text("#!/usr/bin/env bash\nif then\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    "bash",
                    "-c",
                    f'set -euo pipefail; for s in "{s1}" "{s2}"; do bash -n "$s"; done',
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
