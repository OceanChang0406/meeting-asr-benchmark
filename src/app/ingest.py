"""Read-only audio ingestion and normalization to 16 kHz mono 16-bit PCM WAV."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".m4a", ".wav", ".mp3"})
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH_BYTES = 2


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest for a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_canonical_pcm16_wav(path: Path) -> tuple[bool, float]:
    """Return (is_canonical, duration_seconds) for a WAV file, or (False, 0.0)."""
    try:
        with wave.open(str(path), "rb") as wf:
            params = (wf.getframerate(), wf.getnchannels(), wf.getsampwidth())
            frames = wf.getnframes()
            if params == (TARGET_SAMPLE_RATE, TARGET_CHANNELS, TARGET_SAMPLE_WIDTH_BYTES) and frames > 0:
                wf.setpos(frames - 1)
                if len(wf.readframes(1)) != TARGET_SAMPLE_WIDTH_BYTES:
                    return False, 0.0
                return True, frames / float(TARGET_SAMPLE_RATE)
            return False, 0.0
    except (OSError, wave.Error, EOFError, RuntimeError):
        return False, 0.0


def ingest_audio(
    input_path: Path,
    out_wav: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Normalize an M4A, WAV, or MP3 file to canonical 16 kHz mono PCM16 WAV.

    Always leaves ``input_path`` untouched and writes atomically to ``out_wav``.
    """
    if not input_path.exists() or not input_path.is_file():
        raise ValueError(f"Input audio file does not exist or is not a file: {input_path}")

    ext = input_path.suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise ValueError(f"Unsupported audio format {ext!r}; expected one of: {allowed}")

    src_resolved = input_path.resolve()
    dst_resolved = out_wav.resolve()
    if src_resolved == dst_resolved or (out_wav.exists() and input_path.samefile(out_wav)):
        raise ValueError("Output WAV path must differ from input audio path to preserve source read-only")

    if out_wav.exists() and not overwrite:
        raise FileExistsError(f"Output WAV already exists (pass --overwrite to replace): {out_wav}")

    canonical = ext == ".wav" and is_canonical_pcm16_wav(input_path)[0]
    input_sha = sha256_file(input_path)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ingest_", suffix=".wav", dir=str(out_wav.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        if canonical:
            shutil.copyfile(input_path, tmp_path)
        else:
            ffmpeg_path = shutil.which(ffmpeg_bin)
            if not ffmpeg_path:
                raise RuntimeError(f"Required audio decoder {ffmpeg_bin!r} not found on PATH")
            cmd = [
                ffmpeg_path,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(input_path),
                "-vn",
                "-ac",
                str(TARGET_CHANNELS),
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                str(tmp_path),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            if proc.returncode != 0:
                err = (proc.stderr or "").strip() or f"ffmpeg exited with code {proc.returncode}"
                raise RuntimeError(f"Audio decoding failed for {input_path.name}: {err}")
        ok, duration = is_canonical_pcm16_wav(tmp_path)
        if not ok or duration <= 0.0:
            raise RuntimeError(f"Decoded WAV failed 16 kHz mono PCM16 verification: {input_path.name}")
        os.replace(tmp_path, out_wav)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    wav_sha = sha256_file(out_wav)
    return {
        "input_filename": input_path.name,
        "input_sha256": input_sha,
        "input_format": ext.lstrip("."),
        "wav_filename": out_wav.name,
        "wav_sha256": wav_sha,
        "audio_seconds": duration,
        "sample_rate": TARGET_SAMPLE_RATE,
        "channels": TARGET_CHANNELS,
        "sample_width_bytes": TARGET_SAMPLE_WIDTH_BYTES,
        "source_preserved_readonly": True,
    }
