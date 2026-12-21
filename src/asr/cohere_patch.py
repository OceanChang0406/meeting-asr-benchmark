"""Workaround for mlx-audio Cohere v2 CJK byte-fallback word-piece grouping."""

from __future__ import annotations

import re
import unicodedata

_NO_SPACE_LANGS = {"ja", "zh"}
_SPM_WORD_START = "▁"
_BYTE_FALLBACK_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_PATCHED = False
_ALIGNMENT_FALLBACKS: list[dict] = []


def reset_alignment_fallbacks() -> None:
    """Clear recorded CTC alignment fallback events before a new run."""
    _ALIGNMENT_FALLBACKS.clear()


def get_alignment_fallbacks() -> list[dict]:
    """Return a copy of CTC alignment fallback events recorded during the current run."""
    return list(_ALIGNMENT_FALLBACKS)


def set_alignment_fallbacks(events: list[dict]) -> None:
    """Replace the recorded events, e.g. after re-run chunks superseded their original ones."""
    _ALIGNMENT_FALLBACKS[:] = list(events)


def _utf8_expected_len(lead_byte: int) -> int:
    if lead_byte <= 0x7F:
        return 1
    if 0xC0 <= lead_byte <= 0xDF:
        return 2
    if 0xE0 <= lead_byte <= 0xEF:
        return 3
    if 0xF0 <= lead_byte <= 0xF7:
        return 4
    return 1


def _is_ascii_alnum_piece(piece: str) -> bool:
    body = piece[1:] if piece.startswith(_SPM_WORD_START) else piece
    return bool(body) and body.isascii() and body.isalnum()


def group_word_pieces_fixed(pieces: list[str], language: str) -> list[list[str]]:
    """Group tokenizer pieces into words while keeping multi-byte UTF-8 CJK characters intact.

    Upstream mlx-audio==0.6.10 splits ``zh``/``ja`` into one piece per token, which breaks
    multi-token UTF-8 byte-fallback sequences (e.g. ``<0xE5><0x8D><0xA1>``) into invalid U+FFFD
    characters that get silently dropped during CTC normalization.
    """
    if language not in _NO_SPACE_LANGS:
        words: list[list[str]] = []
        for piece in pieces:
            if words and not piece.startswith(_SPM_WORD_START):
                words[-1].append(piece)
            else:
                words.append([piece])
        return words

    groups: list[list[str]] = []
    i = 0
    n = len(pieces)
    while i < n:
        piece = pieces[i]
        m = _BYTE_FALLBACK_RE.fullmatch(piece)
        if m:
            lead = int(m.group(1), 16)
            expected = _utf8_expected_len(lead)
            seq = [piece]
            j = i + 1
            while j < n and len(seq) < expected:
                nxt_m = _BYTE_FALLBACK_RE.fullmatch(pieces[j])
                if not nxt_m:
                    break
                nxt_byte = int(nxt_m.group(1), 16)
                if not (0x80 <= nxt_byte <= 0xBF):
                    break
                seq.append(pieces[j])
                j += 1
            groups.append(seq)
            i = j
            continue

        if (
            groups
            and not piece.startswith(_SPM_WORD_START)
            and _is_ascii_alnum_piece(piece)
            and len(groups[-1]) >= 1
            and all(_is_ascii_alnum_piece(p) for p in groups[-1])
        ):
            groups[-1].append(piece)
        else:
            groups.append([piece])
        i += 1

    return groups


def linear_fallback_align(
    tokenizer,
    text: str,
    language: str,
    chunk_seconds: float,
    offset: float = 0.0,
) -> list[dict]:
    """Assign monotonic linearly-interpolated word timestamps when CTC forced alignment fails."""
    pieces = tokenizer.encode(text, add_special_tokens=False).tokens
    words: list[str] = []
    for group in group_word_pieces_fixed(pieces, language):
        word = tokenizer.decode(
            [tokenizer.token_to_id(p) for p in group],
            skip_special_tokens=False,
        )
        if count_non_punct_chars(word) > 0:
            words.append(word)

    if not words:
        return []

    duration = max(0.0, float(chunk_seconds))
    limit = offset + duration

    def boundary(index: int) -> float:
        if index == 0:
            return offset
        if index == len(words):
            return limit
        return min(limit, max(offset, round(offset + duration * (index / len(words)), 3)))

    return [
        {
            "word": word,
            "text": word,
            "start": boundary(idx),
            "end": boundary(idx + 1),
        }
        for idx, word in enumerate(words)
    ]


def apply_cohere_alignment_patch() -> None:
    """Monkey-patch mlx_audio's Cohere v2 word piece grouper and add CTC fallback idempotently."""
    global _PATCHED
    if _PATCHED:
        return
    import mlx_audio.stt.models.cohere_asr_v2.alignment as cohere_align

    cohere_align._group_word_pieces = group_word_pieces_fixed
    orig_align = cohere_align.WordAligner.align

    def _safe_align(self, text, language, logits, boundary_logits, length, offset=0.0):
        try:
            return orig_align(self, text, language, logits, boundary_logits, length, offset=offset)
        except ValueError as exc:
            chunk_seconds = round(float(length) * 0.01, 3)
            _ALIGNMENT_FALLBACKS.append(
                {
                    "offset": round(float(offset), 3),
                    "chunk_seconds": chunk_seconds,
                    "reason": str(exc),
                    "text_chars": len(text),
                }
            )
            return linear_fallback_align(
                self.tokenizer,
                text,
                language,
                chunk_seconds=chunk_seconds,
                offset=float(offset),
            )

    cohere_align.WordAligner.align = _safe_align
    _PATCHED = True


def count_non_punct_chars(text: str) -> int:
    """Count NFKC-normalized characters excluding whitespace, control, punctuation, and symbols."""
    normalized = unicodedata.normalize("NFKC", text)
    return sum(
        1
        for ch in normalized
        if not ch.isspace() and unicodedata.category(ch)[0] not in ("C", "P", "S")
    )
