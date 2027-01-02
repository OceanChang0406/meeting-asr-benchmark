"""Run a cross-platform ASR + Diarization benchmark on a 16 kHz mono WAV."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import wave
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.asr.native_mlx import MOSS, QWEN, run_native
from src.asr.cohere_guard import (
    DEFAULT_MAX_CHARS_PER_SECOND,
    DEFAULT_MAX_PHRASE_REPEAT,
    DEFAULT_MAX_RERUN_RATIO,
    DEFAULT_MAX_RERUN_WINDOWS,
    DEFAULT_MAX_SAME_CHAR_RUN,
    DEFAULT_RERUN_TIMEOUT_SECONDS,
    GuardThresholds,
)
from src.eval.provenance import collect_provenance
from src.pipeline.fast import (
    MODELS,
    run_cohere_cuda_senko,
    run_cohere_pyannote,
    run_cohere_senko,
    run_cohere_vllm_senko,
    run_vibevoice,
    safe_package_version,
)
from src.pipeline.hybrid import (
    DEFAULT_FALLBACK_MERGE_GAP,
    DEFAULT_FALLBACK_PAD_SEC,
    DEFAULT_HYBRID_MER_COS,
    DEFAULT_MAX_FALLBACK_RATIO,
    DEFAULT_MAX_WINDOW_SECONDS,
    DEFAULT_MIN_WINDOW_OVERLAP_SEC,
    DEFAULT_OVERLAP_MIN_SEC,
    run_hybrid_cohere_vibevoice,
)

def default_hf_home() -> str:
    """Resolve the default portable Hugging Face cache directory."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return str(Path(os.path.expanduser(xdg_cache)) / "huggingface")
    return str(Path.home() / ".cache" / "huggingface")


def _parse_dotenv_value(raw_val: str) -> str:
    """Parse a single .env value, supporting quotes, unquoted inline comments, and leading tilde."""
    val = raw_val.strip()
    if not val or val.startswith("#"):
        return ""
    if val[0] in ("'", '"'):
        quote = val[0]
        end_idx = val.find(quote, 1)
        val = val[1:end_idx] if end_idx != -1 else val[1:]
    else:
        for idx, ch in enumerate(val):
            if ch == "#" and idx > 0 and val[idx - 1].isspace():
                val = val[:idx].strip()
                break
    val = val.strip()
    if val == "~" or val.startswith(("~/", "~\\")):
        val = os.path.expanduser(val)
    return val


def load_dotenv(dotenv_path: Path | None = None) -> dict[str, str]:
    """Load optional KEY=VALUE entries from a local .env file without overriding existing env vars."""
    path = dotenv_path or (REPO_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = _parse_dotenv_value(raw_val)
        if key and val:
            os.environ.setdefault(key, val)
            loaded[key] = os.environ[key]
    return loaded


def validate_yaml_defaults(
    parser: argparse.ArgumentParser,
    pre_defaults: dict[str, Any],
) -> dict[str, Any]:
    """Validate YAML default keys, types, and choices against parser option actions."""
    option_actions = {
        action.dest: action
        for action in parser._actions
        if action.option_strings and action.dest != "help"
    }
    if "mlx_python" in pre_defaults:
        raise ValueError("--mlx-python must be supplied directly on the command line")
    unknown = set(pre_defaults) - set(option_actions)
    if unknown:
        raise ValueError(f"Unknown YAML config keys: {sorted(unknown)}")

    validated: dict[str, Any] = {}
    for key, raw in pre_defaults.items():
        action = option_actions[key]
        many = action.nargs in ("+", "*")
        # Guard thresholds are checked after CLI overrides by resolve_cohere_guard.
        if raw is None and not many and action.nargs != 0 and (
            action.default is None or key.startswith("cohere_guard_")
        ):
            validated[key] = None
            continue
        if many and (not isinstance(raw, list) or (action.nargs == "+" and not raw)):
            raise ValueError(f"Invalid list for YAML key {key!r}")
        values = []
        for val in (raw if many else [raw]):
            if val is None or isinstance(val, (dict, list)):
                raise ValueError(f"YAML key {key!r} requires a non-null scalar value")
            if isinstance(action, (argparse.BooleanOptionalAction, argparse._StoreTrueAction, argparse._StoreFalseAction)):
                if not isinstance(val, bool):
                    raise ValueError(f"YAML key {key!r} must be a boolean, got {type(val).__name__}")
            elif action.type is not None:
                if isinstance(val, bool) and action.type in (int, float):
                    raise ValueError(f"YAML key {key!r} must be {action.type.__name__}, got bool")
                if isinstance(val, float) and action.type is int:
                    raise ValueError(f"YAML key {key!r} must be int, got float")
                try:
                    val = action.type(val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid value {val!r} for YAML key {key!r}") from exc
            if action.choices is not None and val not in action.choices:
                raise ValueError(
                    f"Invalid value {val!r} for YAML key {key!r}; expected one of {tuple(action.choices)}"
                )
            values.append(val)
        validated[key] = values if many else values[0]
    return validated


def load_yaml_defaults(config_path: Path | None) -> dict[str, Any]:
    """Load optional YAML config defaults with hyphens normalized to underscore dest names."""
    if config_path is None:
        return {}
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(raw).__name__}")
    return {str(k).replace("-", "_"): v for k, v in raw.items()}


def build_parser(*, pre_defaults: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    """Create the benchmark CLI parser with optional YAML-sourced defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=(*MODELS, MOSS, QWEN))
    parser.add_argument("--mlx-python", type=Path, help="Isolated local model interpreter")
    parser.add_argument("--model-dir", type=Path, help="Local native MLX weights")
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML defaults file")
    parser.add_argument("--offset", type=float, default=0.0, help="Start time in the original recording")
    parser.add_argument("--transcript-mode", choices=("verbatim", "clean"), default="verbatim")
    parser.add_argument("--senko-segments", choices=("merged", "raw"), default="merged")
    parser.add_argument("--senko-mer-cos", type=float, default=None)
    parser.add_argument("--senko-device", choices=("auto", "coreml", "cuda", "cpu"), default="auto")
    parser.add_argument("--pyannote-mode", choices=("exclusive", "standard"), default="exclusive")
    parser.add_argument("--pyannote-device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--vllm-model", type=str, default="cohere")
    parser.add_argument("--overlap-min-sec", type=float, default=DEFAULT_OVERLAP_MIN_SEC)
    parser.add_argument("--fallback-pad-sec", type=float, default=DEFAULT_FALLBACK_PAD_SEC)
    parser.add_argument("--fallback-merge-gap", type=float, default=DEFAULT_FALLBACK_MERGE_GAP)
    parser.add_argument("--min-window-overlap-sec", type=float, default=DEFAULT_MIN_WINDOW_OVERLAP_SEC)
    parser.add_argument("--max-window-seconds", type=float, default=DEFAULT_MAX_WINDOW_SECONDS)
    parser.add_argument("--max-fallback-ratio", type=float, default=DEFAULT_MAX_FALLBACK_RATIO)
    add_cohere_guard_args(parser)
    parser.add_argument(
        "--allow-online",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow Hugging Face network access (use --no-allow-online to force offline)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output JSON if it exists")
    if pre_defaults:
        parser.set_defaults(**validate_yaml_defaults(parser, pre_defaults))
    return parser


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, argparse.ArgumentParser]:
    """Parse CLI args with two-pass YAML config loading so explicit CLI flags always win."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    known, _ = pre.parse_known_args(argv)
    yaml_defaults = load_yaml_defaults(known.config)
    parser = build_parser(pre_defaults=yaml_defaults)
    # The shared M4 preset's clean mode applies only to the configurable backends.
    if known.config and known.config.resolve() == (REPO_ROOT / "configs/m4_default.yaml").resolve():
        parser.set_defaults(transcript_mode=None)
        args = parser.parse_args(argv)
        if args.transcript_mode is None:
            args.transcript_mode = "verbatim" if args.backend in (MOSS, QWEN) else yaml_defaults.get("transcript_mode", "verbatim")
        return args, parser
    return parser.parse_args(argv), parser


def configure_cache_mode(allow_online: bool) -> None:
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if allow_online:
            os.environ.pop(key, None)
        else:
            os.environ[key] = "1"


def add_cohere_guard_args(parser: argparse.ArgumentParser) -> None:
    """Register experimental Cohere repetition guard CLI flags on ``parser``."""
    parser.add_argument(
        "--cohere-guard",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Experimental MLX/CUDA Cohere repetition guard: re-run chunks stuck in repetition (off by default)",
    )
    parser.add_argument("--cohere-guard-max-same-char", type=int, default=DEFAULT_MAX_SAME_CHAR_RUN)
    parser.add_argument("--cohere-guard-max-phrase-repeat", type=int, default=DEFAULT_MAX_PHRASE_REPEAT)
    parser.add_argument("--cohere-guard-max-chars-per-second", type=float, default=DEFAULT_MAX_CHARS_PER_SECOND)
    parser.add_argument("--cohere-guard-max-rerun-windows", type=int, default=DEFAULT_MAX_RERUN_WINDOWS)
    parser.add_argument("--cohere-guard-max-rerun-ratio", type=float, default=DEFAULT_MAX_RERUN_RATIO)
    parser.add_argument("--cohere-guard-rerun-timeout-seconds", type=float, default=DEFAULT_RERUN_TIMEOUT_SECONDS)


COHERE_GUARD_BACKENDS = (
    "cohere-2b-senko",
    "cohere-nano-senko",
    "cohere-2b-pyannote",
    "hybrid-cohere-vibevoice",
    "cohere-2b-cuda-senko",
    "cohere-nano-cuda-senko",
)


def resolve_cohere_guard(args: argparse.Namespace, parser: argparse.ArgumentParser) -> GuardThresholds | None:
    """Turn the CLI/YAML guard options into settings; explicit CLI flags always win over YAML defaults."""
    if not args.cohere_guard:
        return None
    if args.backend not in COHERE_GUARD_BACKENDS:
        parser.error("--cohere-guard applies only to the MLX/CUDA Cohere backends: " + ", ".join(COHERE_GUARD_BACKENDS))
    try:
        return GuardThresholds(
            max_same_char_run=args.cohere_guard_max_same_char,
            max_phrase_repeat=args.cohere_guard_max_phrase_repeat,
            max_chars_per_second=args.cohere_guard_max_chars_per_second,
            max_rerun_windows=args.cohere_guard_max_rerun_windows,
            max_rerun_ratio=args.cohere_guard_max_rerun_ratio,
            rerun_timeout_seconds=args.cohere_guard_rerun_timeout_seconds,
        ).validated()
    except (ValueError, TypeError) as exc:
        parser.error(f"Invalid --cohere-guard settings: {exc}")


def cohere_guard_effective_config(thresholds: GuardThresholds) -> dict[str, Any]:
    """Guard keys for the recorded effective config, named after the CLI/YAML options."""
    return {
        "cohere_guard": True,
        "cohere_guard_max_same_char": thresholds.max_same_char_run,
        "cohere_guard_max_phrase_repeat": thresholds.max_phrase_repeat,
        "cohere_guard_max_chars_per_second": thresholds.max_chars_per_second,
        "cohere_guard_max_rerun_windows": thresholds.max_rerun_windows,
        "cohere_guard_max_rerun_ratio": thresholds.max_rerun_ratio,
        "cohere_guard_rerun_timeout_seconds": thresholds.rerun_timeout_seconds,
    }


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    if not os.environ.get("HF_HOME"):
        os.environ["HF_HOME"] = default_hf_home()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    args, parser = parse_args(argv)

    if not args.overwrite and args.output.exists():
        parser.error(f"Output path already exists (pass --overwrite to replace): {args.output}")

    configure_cache_mode(args.allow_online)

    with wave.open(str(args.audio), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            parser.error("Input must be a 16 kHz mono 16-bit PCM WAV")
        duration = audio.getnframes() / audio.getframerate()

    if duration <= 0:
        parser.error("Input WAV has no audio frames")
    if args.backend == "vibevoice" and duration > 59 * 60:
        parser.error("This MLX VibeVoice implementation truncates audio beyond 59 minutes")

    local_files_only = not args.allow_online
    cohere_guard = resolve_cohere_guard(args, parser)
    native = args.backend in (MOSS, QWEN)
    if native:
        if not args.model_dir or not args.mlx_python or args.allow_online or args.transcript_mode != "verbatim":
            parser.error("Native MLX requires --model-dir and --mlx-python, offline verbatim only")
        result = run_native(args.backend, args.audio, duration, args.model_dir, args.mlx_python)
    elif args.backend == "vibevoice":
        result = run_vibevoice(args.audio, local_files_only=local_files_only)
    elif args.backend == "cohere-2b-pyannote":
        result = run_cohere_pyannote(
            args.audio,
            backend=args.backend,
            transcript_mode=args.transcript_mode,
            pyannote_mode=args.pyannote_mode,
            pyannote_device=args.pyannote_device,
            local_files_only=local_files_only,
            cohere_guard=cohere_guard,
        )
    elif args.backend == "hybrid-cohere-vibevoice":
        result = run_hybrid_cohere_vibevoice(
            args.audio,
            audio_duration=duration,
            transcript_mode=args.transcript_mode,
            senko_segments=args.senko_segments,
            senko_mer_cos=args.senko_mer_cos,
            senko_device=args.senko_device,
            pyannote_device=args.pyannote_device,
            overlap_min_sec=args.overlap_min_sec,
            fallback_pad_sec=args.fallback_pad_sec,
            fallback_merge_gap=args.fallback_merge_gap,
            min_window_overlap_sec=args.min_window_overlap_sec,
            max_window_seconds=args.max_window_seconds,
            max_fallback_ratio=args.max_fallback_ratio,
            local_files_only=local_files_only,
            cohere_guard=cohere_guard,
        )
    elif args.backend == "cohere-2b-vllm-senko":
        result = run_cohere_vllm_senko(
            args.audio,
            vllm_url=args.vllm_url,
            vllm_model=args.vllm_model,
            senko_segments=args.senko_segments,
            senko_mer_cos=DEFAULT_HYBRID_MER_COS if args.senko_mer_cos is None else args.senko_mer_cos,
            senko_device=args.senko_device,
        )
    elif args.backend in {"cohere-2b-cuda-senko", "cohere-nano-cuda-senko"}:
        cuda_kwargs: dict[str, Any] = {
            "backend": args.backend,
            "transcript_mode": args.transcript_mode,
            "senko_segments": args.senko_segments,
            "senko_mer_cos": DEFAULT_HYBRID_MER_COS if args.senko_mer_cos is None else args.senko_mer_cos,
            "senko_device": args.senko_device,
            "local_files_only": local_files_only,
        }
        if cohere_guard is not None:
            cuda_kwargs["cohere_guard"] = cohere_guard
        result = run_cohere_cuda_senko(args.audio, **cuda_kwargs)
    else:
        result = run_cohere_senko(
            args.audio,
            backend=args.backend,
            transcript_mode=args.transcript_mode,
            senko_segments=args.senko_segments,
            senko_mer_cos=args.senko_mer_cos,
            senko_device=args.senko_device,
            local_files_only=local_files_only,
            cohere_guard=cohere_guard,
        )

    # Note: on Linux ru_maxrss is in KiB while macOS reports bytes; expose raw + normalized platform note.
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = raw_rss * 1024 if sys.platform.startswith("linux") else raw_rss
    device_hint = (
        result.get("senko_device_used")
        or result.get("pyannote_device_used")
        or result.get("overlap_device_used")
        or ("mlx" if safe_package_version("mlx-audio") and args.backend in {"vibevoice", "cohere-nano-senko", "cohere-2b-senko", "cohere-2b-pyannote", "hybrid-cohere-vibevoice"} else None)
    )
    effective_config = {
        "backend": args.backend,
        "transcript_mode": result.get("transcript_mode", args.transcript_mode),
        "senko_segments": args.senko_segments,
        "senko_mer_cos": result.get("senko_mer_cos", args.senko_mer_cos),
        "vllm_model": args.vllm_model,
        "offset": args.offset,
        "senko_device": args.senko_device,
        "pyannote_mode": args.pyannote_mode,
        "pyannote_device": args.pyannote_device,
        "overlap_min_sec": args.overlap_min_sec,
        "fallback_pad_sec": args.fallback_pad_sec,
        "fallback_merge_gap": args.fallback_merge_gap,
        "min_window_overlap_sec": args.min_window_overlap_sec,
        "max_window_seconds": args.max_window_seconds,
        "max_fallback_ratio": args.max_fallback_ratio,
        "allow_online": bool(args.allow_online),
    }
    if cohere_guard is not None:
        # Off keeps the recorded config identical to the published baseline.
        effective_config.update(cohere_guard_effective_config(cohere_guard))

    if native:
        device_hint = "mlx-metal"
        peak_rss_bytes = result["worker_rss_bytes"]
        effective_config = dict(backend=args.backend, offset=args.offset, **result["settings"])
    result.update(
        backend=args.backend,
        audio=args.audio.name,
        source_offset_seconds=args.offset,
        audio_seconds=duration,
        rtf=result["processing_seconds"] / duration,
        peak_process_rss_bytes=peak_rss_bytes,
        mlx_audio_version=safe_package_version("mlx-audio"),
        provenance=collect_provenance(
            repo_root=REPO_ROOT,
            audio_path=args.audio,
            effective_config=effective_config,
            model_revisions=result.get("models"),
            device=device_hint,
        ),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    with args.output.open(mode, encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
