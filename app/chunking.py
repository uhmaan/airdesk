"""Clean Markdown policy text and split it into chunks for embedding.

Pure functions only (no database, no network), so they're easy to unit test.
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

# Tokenizer used by text-embedding-3-small, so token counts match what Azure bills.
ENCODING_NAME = "cl100k_base"

DEFAULT_MAX_TOKENS = 400
DEFAULT_OVERLAP_TOKENS = 60

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TextChunk:
    index: int  # position within the document, from 0
    heading: str  # breadcrumb, e.g. "Checked baggage > Extra bags"
    text: str  # breadcrumb + body: exactly what gets embedded and shown to the model
    token_count: int


@lru_cache
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text))


# ---------------------------------------------------------------- cleaning


def clean_text(raw: str) -> str:
    """Normalise text so the same content always gives the same hash.

    Windows (CRLF) and Linux (LF) copies of a file must hash identically,
    otherwise re-running ingestion on another machine would re-embed everything.
    """
    text = raw.lstrip("﻿")  # byte order mark some Windows editors add
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)  # one byte form for accented letters
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line in a row
    return text.strip() + "\n" if text.strip() else ""


def content_hash(cleaned: str) -> str:
    """SHA-256 of the cleaned text, as 64 hex characters."""
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def extract_title(cleaned: str, fallback: str) -> str:
    """The first level-1 heading, or the fallback (e.g. the file name)."""
    for line in cleaned.split("\n"):
        match = _HEADING.match(line)
        if match and len(match.group(1)) == 1:
            return match.group(2)
    return fallback


# ---------------------------------------------------------------- chunking


def chunk_markdown(
    cleaned: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[TextChunk]:
    """Split a cleaned Markdown document into chunks of at most max_tokens.

    1. Split into sections at headings. Each chunk starts with its heading
       breadcrumb, so a chunk still makes sense on its own.
    2. Split each section into blocks at blank lines. A paragraph, a list or
       a table is one block, so they aren't cut in the middle.
    3. Pack blocks into chunks. If a section needs several chunks, each new
       chunk repeats the last block(s) of the previous one, up to
       overlap_tokens, so text near a boundary appears in both.
    """
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")

    chunks: list[TextChunk] = []
    for heading, body in _sections(cleaned):
        prefix = f"{heading}\n\n"
        body_limit = max_tokens - count_tokens(prefix)
        if body_limit <= 0:
            raise ValueError(f"max_tokens too small for heading: {heading!r}")

        blocks = [piece for block in _blocks(body) for piece in _fit(block, body_limit)]
        for body_text in _pack(blocks, body_limit, overlap_tokens):
            text = prefix + body_text
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    heading=heading,
                    text=text,
                    token_count=count_tokens(text),
                )
            )
    return chunks


def _sections(cleaned: str) -> list[tuple[str, str]]:
    """(breadcrumb, body) for every heading that has text under it."""
    sections: list[tuple[str, str]] = []
    path: list[tuple[int, str]] = []  # (level, title) from the top heading down
    body: list[str] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            breadcrumb = " > ".join(title for _, title in path) or "Document"
            sections.append((breadcrumb, text))
        body.clear()

    for line in cleaned.split("\n"):
        match = _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            path[:] = [(lvl, t) for lvl, t in path if lvl < level]
            path.append((level, match.group(2)))
        else:
            body.append(line)
    flush()
    return sections


def _blocks(body: str) -> list[str]:
    return [block.strip() for block in body.split("\n\n") if block.strip()]


def _fit(block: str, limit: int) -> list[str]:
    """Return the block as is, or split it into pieces that each fit the limit."""
    if count_tokens(block) <= limit:
        return [block]

    lines = block.split("\n")
    if len(lines) > 2 and all(line.startswith("|") for line in lines):
        return _split_table(lines, limit)
    if len(lines) > 1:
        return _pack_units(lines, limit, "\n")

    sentences = _SENTENCE_END.split(block)
    if len(sentences) > 1:
        return _pack_units(sentences, limit, " ")

    # A single sentence longer than the limit: cut by tokens as a last resort.
    tokens = _encoding().encode(block)
    return [_encoding().decode(tokens[i : i + limit]) for i in range(0, len(tokens), limit)]


def _split_table(lines: list[str], limit: int) -> list[str]:
    """Split a table by rows, repeating the header row in every piece."""
    header = lines[:2]  # column names + the |---| separator
    pieces: list[str] = []
    rows: list[str] = []
    for row in lines[2:]:
        if rows and count_tokens("\n".join(header + rows + [row])) > limit:
            pieces.append("\n".join(header + rows))
            rows = []
        rows.append(row)
    pieces.append("\n".join(header + rows))
    return pieces


def _pack_units(units: list[str], limit: int, sep: str) -> list[str]:
    """Greedily join small units (lines or sentences) into pieces under the limit."""
    pieces: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and count_tokens(sep.join(current + [unit])) > limit:
            pieces.append(sep.join(current))
            current = []
        if count_tokens(unit) > limit:
            pieces.extend(_fit(unit, limit))
        else:
            current.append(unit)
    if current:
        pieces.append(sep.join(current))
    return pieces


def _pack(blocks: list[str], limit: int, overlap_tokens: int) -> list[str]:
    """Join blocks into chunk bodies under the limit, with overlap between them."""
    bodies: list[str] = []
    current: list[str] = []
    for block in blocks:
        if current and count_tokens("\n\n".join(current + [block])) > limit:
            bodies.append("\n\n".join(current))
            overlap = _tail(current, overlap_tokens)
            # Keep the overlap only if the next block still fits with it.
            if count_tokens("\n\n".join(overlap + [block])) > limit:
                overlap = []
            current = overlap
        current.append(block)
    if current:
        bodies.append("\n\n".join(current))
    return bodies


def _tail(blocks: list[str], budget: int) -> list[str]:
    """The last blocks whose combined size fits the overlap budget."""
    tail: list[str] = []
    for block in reversed(blocks):
        if count_tokens("\n\n".join([block] + tail)) > budget:
            break
        tail.insert(0, block)
    return tail
