"""Minimal reversible Traditional Chinese display layer (P-008C for P-009C v0.1).

Uses OpenCC ``s2tw`` strictly (no phrase substitution ``s2twp``) when installed,
protects URLs, emails, paths, inline code, technical identifiers, numbers/units,
and custom literal terms, and inserts CJK/ASCII spacing outside protected spans.
When OpenCC ``s2tw`` is unavailable, preserves original text and emits a warning.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Any, Callable, Sequence

ConverterFn = Callable[[str], str]

# Structured spans take precedence over custom terms so short terms cannot slice URLs/emails/paths.
_PUNCT_STOP_CLASS = r"\s\u3000-\u303f\uff00-\uffef<>\"'`"
_URL_MID_CHAR = rf"[^{_PUNCT_STOP_CLASS},;:!)(\[\]{{}}]"
_URL_END_CHAR = rf"[^{_PUNCT_STOP_CLASS}.,;:!?)(\[\]{{}}]"
_URL_BODY = rf"(?:[/?#](?:{_URL_MID_CHAR}|,(?=[A-Za-z0-9\-._~:/?#\[\]@!$&'*+;=]))*{_URL_END_CHAR})?"
_PATH_CHAR = rf"[^{_PUNCT_STOP_CLASS}/\\,;:!?)(\[\]{{}}]"
_PATH_END_CHAR = rf"[^{_PUNCT_STOP_CLASS}/\\.,;:!?)(\[\]{{}}]"

_STRUCTURED_PROTECTED_PATTERNS: tuple[str, ...] = (
    r"`[^`\n]+`",
    rf"https?://[A-Za-z0-9.-]+(?::\d+)?{_URL_BODY}",
    rf"www\.[A-Za-z0-9.-]+(?::\d+)?{_URL_BODY}",
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    rf"(?:~|\.\.?)?/(?:{_PATH_CHAR}+/)+(?:{_PATH_CHAR}*{_PATH_END_CHAR})?",
)
_TOKEN_PROTECTED_PATTERNS: tuple[str, ...] = (
    r"[A-Za-z0-9]+(?:[/_.\-][A-Za-z0-9]+)+",
    r"\d+(?:\.\d+)?%?(?:[A-Za-z]+)?",
)

_CJK_TO_ASCII_RE = re.compile(r"([\u4e00-\u9fff])([A-Za-z0-9])")
_ASCII_TO_CJK_RE = re.compile(r"([A-Za-z0-9])([\u4e00-\u9fff])")
_PLACEHOLDER_PREFIX = "\ue000P009C"
_PLACEHOLDER_SUFFIX = "\ue001"


def _make_protected_regex(protected_terms: Sequence[str]) -> re.Pattern[str]:
    parts: list[str] = list(_STRUCTURED_PROTECTED_PATTERNS)
    cleaned_terms = sorted({t for t in protected_terms if isinstance(t, str) and t}, key=len, reverse=True)
    if cleaned_terms:
        parts.extend(re.escape(term) for term in cleaned_terms)
    parts.extend(_TOKEN_PROTECTED_PATTERNS)
    return re.compile("|".join(parts))


def _choose_sentinel_base(text: str) -> tuple[str, str]:
    prefix = _PLACEHOLDER_PREFIX
    suffix = _PLACEHOLDER_SUFFIX
    idx = 0
    while prefix in text or suffix in text:
        idx += 1
        prefix = f"\ue000P009C_{idx}_"
        suffix = f"_{idx}\ue001"
    return prefix, suffix


def mask_protected_spans(
    text: str,
    protected_terms: Sequence[str] = (),
) -> tuple[str, list[tuple[str, str]]]:
    """Replace protected spans with collision-free sentinels, returning (masked, pairs)."""
    if not text:
        return text, []
    prefix, suffix = _choose_sentinel_base(text)
    pattern = _make_protected_regex(protected_terms)
    pairs: list[tuple[str, str]] = []

    def _repl(match: re.Match[str]) -> str:
        token = f"{prefix}{len(pairs)}{suffix}"
        pairs.append((token, match.group(0)))
        return token

    return pattern.sub(_repl, text), pairs


def restore_protected_spans(text: str, pairs: Sequence[tuple[str, str]]) -> str:
    """Restore masked protected spans verbatim."""
    out = text
    for token, original in pairs:
        out = out.replace(token, original)
    return out


def add_cjk_ascii_spacing(text: str) -> str:
    """Insert a single ASCII space between adjacent CJK and ASCII alphanumeric characters."""
    out = _CJK_TO_ASCII_RE.sub(r"\1 \2", text)
    out = _ASCII_TO_CJK_RE.sub(r"\1 \2", out)
    return out


def resolve_s2tw_converter() -> tuple[ConverterFn | None, str, str | None]:
    """Locate an offline OpenCC ``s2tw`` converter (never ``s2twp``).

    Returns (converter_fn, name, warning_or_none).
    """
    for mod_name in ("opencc", "opencc_python_reimplemented"):
        try:
            mod = __import__(mod_name)
            engine = mod.OpenCC("s2tw")
            return (lambda s, _e=engine: str(_e.convert(s))), f"{mod_name}:s2tw", None
        except Exception:
            continue

    opencc_bin = shutil.which("opencc")
    if opencc_bin:
        def _cli_convert(s: str, _bin: str = opencc_bin) -> str:
            proc = subprocess.run(
                [_bin, "-c", "s2tw.json"],
                input=s,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                err = (proc.stderr or "").strip() or f"exit {proc.returncode}"
                raise RuntimeError(f"opencc s2tw failed: {err}")
            out = proc.stdout
            if out.endswith("\n") and not s.endswith("\n"):
                out = out[:-1]
            return out

        # Quick offline smoke check so missing config fails cleanly up front.
        try:
            _cli_convert("")
            return _cli_convert, "opencc-cli:s2tw", None
        except Exception as exc:
            return (
                None,
                "fallback_original",
                f"OpenCC s2tw CLI unavailable ({exc}); preserved original script (CJK/ASCII spacing still applied)",
            )

    return (
        None,
        "fallback_original",
        "OpenCC s2tw unavailable; preserved original script (CJK/ASCII spacing still applied)",
    )


def _is_cjk_char(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def format_display_text(
    raw_text: str,
    *,
    protected_terms: Sequence[str] = (),
    converter_fn: ConverterFn | None = None,
    converter_name: str | None = None,
    resolve_converter: bool = True,
    fallback_warning: str | None = None,
) -> dict[str, Any]:
    """Format raw ASR text into a reversible display layer without mutating raw text."""
    if not isinstance(raw_text, str):
        raise ValueError("raw_text must be a string")

    warning: str | None = None
    if converter_fn is not None:
        conv: ConverterFn | None = converter_fn
        conv_name = converter_name or "custom:s2tw"
        status = "converted"
    elif resolve_converter:
        conv, conv_name, warning = resolve_s2tw_converter()
        status = "converted" if conv is not None else "fallback_original"
    else:
        conv = None
        conv_name = converter_name or "fallback_original"
        status = "fallback_original"
        warning = fallback_warning

    masked, pairs = mask_protected_spans(raw_text, protected_terms)
    converted = masked
    if conv is not None:
        try:
            converted = conv(masked)
        except Exception as exc:
            converted = masked
            conv_name = "fallback_original"
            status = "fallback_original"
            warning = f"OpenCC s2tw conversion failed ({exc}); preserved original script (CJK/ASCII spacing still applied)"

    spaced_tokens: list[tuple[str, str]] = [(tok, orig) for tok, orig in pairs]
    out = add_cjk_ascii_spacing(converted)
    if spaced_tokens:
        # Handle CJK/ASCII boundaries around protected tokens while preserving token interiors verbatim.
        for tok, orig in spaced_tokens:
            if not orig:
                continue
            esc = re.escape(tok)
            if orig[0].isascii() and orig[0].isalnum():
                out = re.sub(rf"([\u4e00-\u9fff]){esc}", rf"\1 {tok}", out)
            elif _is_cjk_char(orig[0]):
                out = re.sub(rf"([A-Za-z0-9]){esc}", rf"\1 {tok}", out)
            if orig[-1].isascii() and (orig[-1].isalnum() or orig[-1] == "%"):
                out = re.sub(rf"{esc}([\u4e00-\u9fff])", rf"{tok} \1", out)
            elif _is_cjk_char(orig[-1]):
                out = re.sub(rf"{esc}([A-Za-z0-9])", rf"{tok} \1", out)
    restored = restore_protected_spans(out, spaced_tokens)

    return {
        "display": restored,
        "converter": conv_name,
        "status": status,
        "warning": warning,
        "protected_spans": [orig for _, orig in pairs],
    }
