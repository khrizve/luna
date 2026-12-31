"""Live web search (Gemini grounding + DuckDuckGo fallback), URL reader & YouTube summarizer."""

from __future__ import annotations

import json
import logging
import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

import requests

from luna_core.brain.registry import ToolRegistry
from luna_core.context import AppContext

_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
_BLOCK_TAGS = frozenset({"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article"})
_MAX_DOWNLOAD_BYTES = 1_500_000
_HEADERS = {"User-Agent": "LunaAssistant/2.0"}


class _ReadableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        _ = attrs
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in _BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in _BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self.text_parts.append(data)


def extract_readable_text(html_body: str, max_chars: int = 8000) -> tuple[str, str]:
    """Extract (title, readable_text) from HTML using stdlib HTMLParser."""
    parser = _ReadableHTMLParser()
    parser.feed(str(html_body or ""))
    parser.close()

    title = re.sub(r"\s+", " ", "".join(parser.title_parts)).strip()
    raw_text = "".join(parser.text_parts)
    lines: list[str] = []
    for line in raw_text.splitlines():
        cleaned = re.sub(r"[ \t\r\f\v]+", " ", line).strip()
        if cleaned:
            lines.append(cleaned)
    body = "\n".join(lines)
    return title, body[: max(100, int(max_chars))]


def _normalize_http_url(url: str) -> tuple[str | None, str | None]:
    raw = str(url or "").strip()
    if not raw:
        return None, "URL cannot be empty."
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        return None, f"Unsupported URL scheme '{parsed.scheme}'. Only http and https are allowed."
    if not parsed.netloc:
        return None, f"Invalid URL: {url}"
    return raw, None


def fetch_webpage_content(url: str, max_chars: int = 8000) -> dict[str, Any]:
    """Fetch an HTTP(S) URL (max 1.5 MB) and return readable text content."""
    norm_url, err = _normalize_http_url(url)
    if err or not norm_url:
        return {"ok": False, "error": err or "Invalid URL."}

    limit = max(200, min(20000, int(max_chars)))
    try:
        resp = requests.get(norm_url, headers=_HEADERS, timeout=12, stream=True)
        resp.raise_for_status()
        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=16384):
            if not chunk:
                continue
            remaining = _MAX_DOWNLOAD_BYTES - total
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
            chunks.append(chunk)
            total += len(chunk)
        raw_bytes = b"".join(chunks)
        encoding = resp.encoding or "utf-8"
        decoded = raw_bytes.decode(encoding, errors="replace")
        ctype = str(resp.headers.get("Content-Type", "")).lower()
        final_url = str(resp.url)

        if "html" in ctype or "<html" in decoded[:500].lower():
            title, full_text = extract_readable_text(decoded, max_chars=limit + 1)
            truncated = len(full_text) > limit
            return {
                "ok": True,
                "url": final_url,
                "title": title,
                "content": full_text[:limit],
                "truncated": truncated,
            }

        truncated = len(decoded) > limit
        return {
            "ok": True,
            "url": final_url,
            "title": "",
            "content": decoded[:limit],
            "truncated": truncated,
        }
    except Exception as e:
        logging.error(f"fetch_webpage error for {norm_url}: {e}")
        return {"ok": False, "error": str(e)}


class _DuckDuckGoHTMLParser(HTMLParser):
    """Minimal stdlib parser for DuckDuckGo HTML search results."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._cur_url = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []

    def _flush(self) -> None:
        title = re.sub(r"\s+", " ", "".join(self._cur_title)).strip()
        snippet = re.sub(r"\s+", " ", "".join(self._cur_snippet)).strip()
        if title and self._cur_url:
            self.results.append({"title": title, "url": self._cur_url, "snippet": snippet})
        self._cur_url = ""
        self._cur_title = []
        self._cur_snippet = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")
        if tag.lower() == "a" and "result__a" in cls:
            if self._cur_url:
                self._flush()
            href = attr_map.get("href", "")
            self._cur_url = _unwrap_ddg_url(href)
            self._in_title = True
        elif tag.lower() in ("a", "div", "span") and "result__snippet" in cls:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "a" and self._in_title:
            self._in_title = False
        elif t in ("a", "div", "span") and self._in_snippet:
            self._in_snippet = False
            if self._cur_url:
                self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)

    def close(self) -> None:
        super().close()
        if self._cur_url:
            self._flush()


def _unwrap_ddg_url(href: str) -> str:
    raw = str(href or "").strip()
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urlparse(raw)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        target = qs.get("uddg", [""])[0]
        if target:
            return unquote(target)
    return raw


def _duckduckgo_html_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    try:
        resp = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers=_HEADERS,
            timeout=10,
        )
        if resp.status_code != 200 or not resp.text:
            return []
        parser = _DuckDuckGoHTMLParser()
        parser.feed(resp.text)
        parser.close()
        return parser.results[:max_results]
    except Exception as e:
        logging.debug(f"DuckDuckGo HTML search failed: {e}")
        return []


def _wikipedia_summary(query: str) -> dict[str, str] | None:
    try:
        slug = quote(query.strip().replace(" ", "_"))
        resp = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            headers=_HEADERS,
            timeout=6,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        extract = str(data.get("extract") or "").strip()
        if not extract or data.get("type") == "disambiguation":
            return None
        title = str(data.get("title") or query).strip()
        url = str(data.get("content_urls", {}).get("desktop", {}).get("page") or "").strip()
        return {"title": title, "extract": extract[:800], "url": url}
    except Exception:
        return None


def _keyless_web_search(query: str) -> dict[str, Any]:
    """Keyless web search combining DuckDuckGo Instant Answer, HTML results, and Wikipedia."""
    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    def _add_source(title: str, url: str) -> None:
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append({"title": title or url, "url": url})

    answer_parts: list[str] = []
    results: list[dict[str, str]] = []

    # 1. DuckDuckGo Instant Answer JSON
    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
            headers=_HEADERS,
            timeout=8,
        )
        if resp.status_code == 200:
            data = resp.json()
            abstract = str(data.get("AbstractText") or "").strip()
            heading = str(data.get("Heading") or "").strip()
            abstract_url = str(data.get("AbstractURL") or "").strip()
            if abstract:
                answer_parts.append(abstract)
                _add_source(heading or abstract_url, abstract_url)
            else:
                for item in (data.get("RelatedTopics") or [])[:3]:
                    if isinstance(item, dict) and item.get("Text"):
                        answer_parts.append(str(item["Text"]).strip())
    except Exception as e:
        logging.debug(f"DuckDuckGo instant answer failed: {e}")

    # 2. DuckDuckGo HTML search results (real web links + snippets)
    html_results = _duckduckgo_html_search(query, max_results=5)
    for item in html_results:
        results.append(item)
        _add_source(item["title"], item["url"])
        if not answer_parts and item.get("snippet"):
            answer_parts.append(f"{item['title']}: {item['snippet']}")

    # 3. Wikipedia summary enrichment when no rich instant answer yet
    if not answer_parts:
        wiki = _wikipedia_summary(query)
        if wiki is not None:
            answer_parts.append(wiki["extract"])
            _add_source(f"Wikipedia: {wiki['title']}", wiki["url"])

    if not answer_parts and not results:
        return {"ok": True, "source": "duckduckgo", "answer": "No instant answer found.", "results": [], "sources": []}

    return {
        "ok": True,
        "source": "duckduckgo",
        "answer": "\n".join(answer_parts[:4]).strip(),
        "results": results,
        "sources": sources[:8],
    }


def _duckduckgo_fallback(query: str) -> dict[str, Any]:
    return _keyless_web_search(query)


def search_live_web_info(ctx: AppContext, query: str) -> dict[str, Any]:
    """Use Gemini google_search grounding only in Gemini mode; otherwise keyless web search."""
    q = str(query or "").strip()
    if not q:
        return {"ok": False, "error": "Search query cannot be empty."}

    api_key = ctx.config.gemini_api_key
    if ctx.config.llm_provider == "gemini" and api_key:
        model = ctx.config.gemini_model
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": api_key},
                headers={"content-type": "application/json"},
                json={
                    "contents": [{"role": "user", "parts": [{"text": q}]}],
                    "tools": [{"google_search": {}}],
                    "generationConfig": {"maxOutputTokens": 1024},
                },
                timeout=20,
            )
            data = resp.json()
            candidates = data.get("candidates", [])
            if resp.status_code == 200 and candidates:
                cand = candidates[0]
                parts = cand.get("content", {}).get("parts", [])
                answer_parts = [
                    str(p["text"]).strip()
                    for p in parts
                    if "text" in p and not p.get("thought")
                ]
                answer = "\n".join(p for p in answer_parts if p).strip()
                seen_urls: set[str] = set()
                sources: list[dict[str, str]] = []
                chunks = cand.get("groundingMetadata", {}).get("groundingChunks", [])
                for ch in chunks:
                    web = ch.get("web") if isinstance(ch, dict) else None
                    if not isinstance(web, dict):
                        continue
                    uri = str(web.get("uri") or "").strip()
                    title = str(web.get("title") or uri).strip()
                    if uri and uri not in seen_urls:
                        seen_urls.add(uri)
                        sources.append({"title": title, "url": uri})
                if answer:
                    return {
                        "ok": True,
                        "source": "gemini_google_search",
                        "answer": answer,
                        "sources": sources[:8],
                    }
        except Exception as e:
            logging.warning(f"Gemini grounding search failed, using fallback: {e}")

    return _duckduckgo_fallback(q)


def _parse_subtitle_text(raw: str, ext: str) -> str:
    """Parse json3 or vtt/srt caption payloads into readable plain text."""
    fmt = str(ext or "").lower()
    if fmt == "json3":
        try:
            data = json.loads(raw)
        except ValueError:
            return ""
        chunks: list[str] = []
        for event in data.get("events", []):
            segs = event.get("segs") if isinstance(event, dict) else None
            if not isinstance(segs, list):
                continue
            line = "".join(str(s.get("utf8", "")) for s in segs if isinstance(s, dict))
            line = re.sub(r"\s+", " ", line).strip()
            if line and (not chunks or chunks[-1] != line):
                chunks.append(line)
        return " ".join(chunks)

    # VTT / SRT
    lines: list[str] = []
    for raw_line in str(raw or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.upper().startswith(("WEBVTT", "KIND:", "LANGUAGE:", "NOTE")):
            continue
        if line.isdigit():
            continue
        if "-->" in line:
            continue
        line = re.sub(r"<[^>]+>", "", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line and (not lines or lines[-1] != line):
            lines.append(line)
    return " ".join(lines)


def _pick_caption_track(info: dict[str, Any]) -> tuple[str, str] | None:
    lang_keys = ("en", "en-US", "en-GB", "en-orig")
    pref_exts = ("json3", "vtt", "srt")
    for bucket_name in ("subtitles", "automatic_captions"):
        bucket = info.get(bucket_name)
        if not isinstance(bucket, dict):
            continue
        for lang in lang_keys:
            tracks = bucket.get(lang)
            if not isinstance(tracks, list):
                continue
            for ext in pref_exts:
                for tr in tracks:
                    if isinstance(tr, dict) and tr.get("ext") == ext and tr.get("url"):
                        return str(tr["url"]), ext
    return None


def summarize_youtube_video(url_or_query: str, max_chars: int = 8000) -> dict[str, Any]:
    """Fetch YouTube video metadata and English caption transcript via yt-dlp."""
    target = str(url_or_query or "").strip()
    if not target:
        return {"ok": False, "error": "Please provide a YouTube URL or search query."}

    is_url = target.startswith(("http://", "https://"))
    spec = target if is_url else f"ytsearch1:{target}"
    limit = max(200, min(20000, int(max_chars)))

    try:
        import yt_dlp

        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": False,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(spec, download=False)
        if isinstance(info, dict) and info.get("entries"):
            info = info["entries"][0]
        if not isinstance(info, dict):
            return {"ok": False, "error": "Could not retrieve YouTube video information."}

        transcript = ""
        track = _pick_caption_track(info)
        if track is not None:
            sub_url, sub_ext = track
            try:
                sub_resp = requests.get(sub_url, headers=_HEADERS, timeout=12)
                sub_resp.raise_for_status()
                transcript = _parse_subtitle_text(sub_resp.text, sub_ext)
            except Exception as e:
                logging.debug(f"Failed fetching YouTube captions: {e}")

        truncated = len(transcript) > limit
        return {
            "ok": True,
            "title": str(info.get("title") or ""),
            "uploader": str(info.get("uploader") or info.get("channel") or ""),
            "duration_seconds": info.get("duration"),
            "url": str(info.get("webpage_url") or target),
            "description": str(info.get("description") or "")[:1500],
            "transcript": transcript[:limit],
            "transcript_truncated": truncated,
            "has_transcript": bool(transcript),
        }
    except Exception as e:
        logging.error(f"summarize_youtube error for {target}: {e}")
        return {"ok": False, "error": str(e)}


def register(registry: ToolRegistry, ctx: AppContext) -> None:
    @registry.tool(
        name="search_live_web",
        description=(
            "Search the live web for up-to-date facts, news, documentation, prices, or scores."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Web search query."},
            },
            "required": ["query"],
        },
    )
    def search_live_web(query: str) -> dict[str, Any]:
        return search_live_web_info(ctx, query)

    @registry.tool(
        name="fetch_webpage",
        description="Fetch an HTTP(S) webpage and extract its readable title and text content.",
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "HTTP(S) URL or domain to read."},
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum characters to return (200-20000, default 8000).",
                },
            },
            "required": ["url"],
        },
    )
    def fetch_webpage(url: str, max_chars: int = 8000) -> dict[str, Any]:
        return fetch_webpage_content(url, max_chars=max_chars)

    @registry.tool(
        name="summarize_youtube",
        description=(
            "Fetch metadata and English transcript excerpt for a YouTube URL or search query "
            "so you can summarize the video."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url_or_query": {
                    "type": "string",
                    "description": "YouTube video URL or search phrase.",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum transcript characters (200-20000, default 8000).",
                },
            },
            "required": ["url_or_query"],
        },
    )
    def summarize_youtube(url_or_query: str, max_chars: int = 8000) -> dict[str, Any]:
        return summarize_youtube_video(url_or_query, max_chars=max_chars)
