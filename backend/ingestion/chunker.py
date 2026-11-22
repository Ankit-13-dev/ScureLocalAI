from __future__ import annotations

import re
from pathlib import Path
from typing import Any, TypedDict


class _ChunkBase(TypedDict):
    text: str
    page: int
    chunk_index: int


class Chunk(_ChunkBase, total=False):
    """Optional fields are added for PDFs by structure.annotate_chunks()."""

    section_id: str
    section_title: str
    section_path: str
    section_ids: str      # all sections the chunk touches, best first (only when more than one)
    element: str          # "figure" for chunks that hold a vision-model image description
    figure_id: str
    section_source: str   # "matched" | "inherited"
    block_idx: int        # reading-order index of the block where the chunk starts
    y0: float


_SENTENCE_END = re.compile(r'(?<=[.!?…])["\u201d\u2019\')\]]*\s+(?=["\u201c\u2018\'(\[]?[A-Z0-9\u00c0-\u00dd])')


def split_sentences(text: str) -> list[str]:
    """Split text into sentences (quotes stay attached; a very long run is split on word boundaries)."""
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]


def _hard_split(sentence: str, limit: int) -> list[str]:
    """A "sentence" longer than a whole chunk (tables, lists, no punctuation): cut it on word boundaries."""
    words, pieces, current = sentence.split(), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > limit:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


_SPREAD_NUMBERS = re.compile(r"^(\d{1,3}) (\d{1,3}) (?=\D)")


def _strip_spread_numbers(text: str) -> str:
    """Drop the printed page numbers of a two-page spread ("8 9 Long long ago...") from the start."""
    match = _SPREAD_NUMBERS.match(text)
    if match and int(match.group(2)) == int(match.group(1)) + 1:
        return text[match.end():]
    return text


def chunk_text_smart(pages: list[str], chunk_size: int, overlap: int) -> list[Chunk]:
    """Sentence-aware chunking.

    Chunks are packed from whole sentences up to ``chunk_size`` characters, so a sentence such as
    "her mother said: ..." is never cut in half, and each chunk starts with the last sentence(s)
    of the previous one (up to ``overlap`` characters) so a pronoun at a boundary keeps its subject.
    Same output shape as :func:`chunk_text`.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap must be zero or greater")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    chunk_index = 0
    for page_number, page_text in enumerate(pages, start=1):
        text = _strip_spread_numbers(" ".join(page_text.split()))
        if not text:
            continue

        units: list[str] = []
        for sentence in split_sentences(text):
            units.extend(_hard_split(sentence, chunk_size) if len(sentence) > chunk_size else [sentence])

        current: list[str] = []
        size = 0
        new_in_current = 0          # sentences in `current` that were not carried over as overlap
        for unit in units:
            added = len(unit) + (1 if current else 0)
            if current and size + added > chunk_size:
                chunks.append({"text": " ".join(current), "page": page_number, "chunk_index": chunk_index})
                chunk_index += 1
                carry: list[str] = []
                carried = 0
                for previous in reversed(current):
                    if carried + len(previous) + (1 if carry else 0) > overlap:
                        break
                    carry.insert(0, previous)
                    carried += len(previous) + (1 if len(carry) > 1 else 0)
                current, size, new_in_current = carry, carried, 0
                added = len(unit) + (1 if current else 0)
            current.append(unit)
            size += added
            new_in_current += 1
        if current and new_in_current:
            chunks.append({"text": " ".join(current), "page": page_number, "chunk_index": chunk_index})
            chunk_index += 1
    return chunks


def make_chunks(pages: list[str], retrieval: Any) -> list[Chunk]:
    """Chunk pages the way ``retrieval.chunking`` says (sentence-aware by default)."""
    chooser = chunk_text if getattr(retrieval, "chunking", "sentence") == "window" else chunk_text_smart
    return chooser(pages, chunk_size=retrieval.chunk_size, overlap=retrieval.chunk_overlap)


def embedding_text(chunk: dict, filename: str, enabled: bool = True) -> str:
    """The text that is *embedded* for a chunk: its content plus where it sits (document, section, page).

    The stored / displayed chunk text is not changed.  Putting the location into the vector lets a
    question such as "what is her mother wearing" match the right story section and page.
    """
    text = str(chunk["text"])
    if not enabled:
        return text
    title = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    section = str(chunk.get("section_path") or "")
    where = " | ".join(part for part in (title, section, f"page {chunk.get('page')}") if part)
    return f"[{where}]\n{text}"


def chunk_text(pages: list[str], chunk_size: int, overlap: int) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap must be zero or greater")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    chunk_index = 0
    step = chunk_size - overlap

    for page_number, page_text in enumerate(pages, start=1):
        text = " ".join(page_text.split())
        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"text": chunk, "page": page_number, "chunk_index": chunk_index})
                chunk_index += 1
            if end == len(text):
                break
            start += step

    return chunks
