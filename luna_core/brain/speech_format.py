"""Pure-Python formatters separating rich Markdown chat output from spoken TTS."""

from __future__ import annotations

import html
import re

_FENCED_CODE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_SAFE_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_ANY_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)\s]+\)")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_BULLET_RE = re.compile(r"^(\s*)[-*]\s+")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
KNOWN_EMOTIONS = frozenset(
    {"happy", "excited", "thinking", "surprised", "calm", "playful", "shy", "sad"}
)
_LEADING_EMOTION_RE = re.compile(r"^\s*\[([a-zA-Z]+)\]\s*")


def extract_emotion_tag(text: str) -> tuple[str | None, str]:
    """Strip a leading [emotion] tag if it names a known emotion; otherwise keep text intact."""
    raw = str(text or "")
    m = _LEADING_EMOTION_RE.match(raw)
    if not m:
        return None, raw
    tag = m.group(1).lower()
    if tag not in KNOWN_EMOTIONS:
        return None, raw
    return tag, raw[m.end() :].lstrip()


def markdown_to_html(text: str) -> str:
    """Safely convert a subset of Markdown into QLabel-compatible HTML."""
    escaped = html.escape(str(text or ""))

    code_blocks: list[str] = []

    def _stash_code_block(match: re.Match[str]) -> str:
        lang = match.group(1).strip()
        code = match.group(2).rstrip("\r\n")
        lang_html = (
            f'<div style="color:#8b86b8; font-size:10px; margin-bottom:3px;">{lang}</div>'
            if lang
            else ""
        )
        rendered = (
            '<pre style="background:#0a0a1a; border:1px solid #332a66; '
            "border-radius:6px; padding:6px 8px; margin:4px 0; "
            'font-family:monospace; font-size:12px; white-space:pre-wrap;">'
            f"{lang_html}{code}</pre>"
        )
        token = f"\x00CODEBLOCK{len(code_blocks)}\x00"
        code_blocks.append(rendered)
        return token

    work = _FENCED_CODE_RE.sub(_stash_code_block, escaped)

    inline_codes: list[str] = []

    def _stash_inline_code(match: re.Match[str]) -> str:
        code = match.group(1)
        rendered = (
            '<code style="background:#0a0a1a; padding:1px 4px; '
            f'border-radius:4px; font-family:monospace;">{code}</code>'
        )
        token = f"\x00INLINECODE{len(inline_codes)}\x00"
        inline_codes.append(rendered)
        return token

    work = _INLINE_CODE_RE.sub(_stash_inline_code, work)

    # Line-level headings and bullets before inline bold/italic.
    lines = work.split("\n")
    formatted_lines: list[str] = []
    for line in lines:
        hm = _HEADING_RE.match(line)
        if hm:
            formatted_lines.append(f"<b>{hm.group(1)}</b>")
        else:
            formatted_lines.append(_BULLET_RE.sub(r"\1• ", line))
    work = "\n".join(formatted_lines)

    # Safe http(s) links only; other schemes (e.g., javascript:) stay plain text.
    work = _SAFE_LINK_RE.sub(r'<a href="\2" style="color:#00e5ff;">\1</a>', work)

    work = _BOLD_RE.sub(r"<b>\1</b>", work)
    work = _ITALIC_RE.sub(r"<i>\1</i>", work)

    work = work.replace("\n", "<br>")

    for idx, rendered in enumerate(inline_codes):
        work = work.replace(f"\x00INLINECODE{idx}\x00", rendered)
    for idx, rendered in enumerate(code_blocks):
        token = f"\x00CODEBLOCK{idx}\x00"
        work = work.replace(f"<br>{token}<br>", rendered)
        work = work.replace(f"<br>{token}", rendered)
        work = work.replace(f"{token}<br>", rendered)
        work = work.replace(token, rendered)

    return work


def normalize_for_speech(text: str) -> str:
    """Convert units, symbols, and telemetry separators into natural spoken words."""
    out = str(text or "")
    out = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*C\b", r"\1 degrees", out)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*F\b", r"\1 degrees Fahrenheit", out)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", out)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*GB\b", r"\1 gigabytes", out, flags=re.IGNORECASE)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*MB\b", r"\1 megabytes", out, flags=re.IGNORECASE)
    # Numeric ratios only (never URLs)
    out = re.sub(r"(?<!\S)(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)(?!\S|/)", r"\1 out of \2", out)
    out = out.replace(" | ", ", ")
    out = re.sub(r"\s*,\s*,+", ", ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def prepare_speech_text(
    text: str,
    max_chars: int = 320,
    max_sentences: int = 3,
) -> str:
    """Strip Markdown/code from text and shorten it for concise TTS playback."""
    raw = str(text or "")
    has_code = bool(_FENCED_CODE_RE.search(raw))
    cleaned = _FENCED_CODE_RE.sub(" ", raw)

    # Replace links with their visible label and strip inline formatting.
    cleaned = _ANY_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    cleaned = re.sub(r"[*_]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        return "I've shared the code in the chat." if has_code else ""

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    selected: list[str] = []
    truncated = False
    total_len = 0

    for idx, sent in enumerate(sentences):
        if idx >= max_sentences:
            truncated = True
            break
        add_len = len(sent) + (1 if selected else 0)
        if not selected and len(sent) > max_chars:
            cut = sent[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
            if not cut:
                cut = sent[:max_chars].rstrip()
            selected.append(cut + "...")
            truncated = True
            break
        if total_len + add_len > max_chars:
            truncated = True
            break
        selected.append(sent)
        total_len += add_len

    result = " ".join(selected).strip()
    low = result.lower()
    if has_code and "code" not in low and "chat" not in low:
        result = f"{result} I've put the code in the chat."
    elif truncated:
        result = f"{result} The full details are in the chat."
    return normalize_for_speech(result)
