"""Link retrieved text to the pictures that sit next to it (and the other way round).

A question such as "what is her mother wearing?" is answered by text ("...her mother said...")
and by a picture on the same page.  Nothing in the picture's pixels says "mother"; the link comes
from *where things are*: the picture and the paragraph share a page / section and are close in
reading order, and the question's rare words (mother) appear in the picture's own text (its
description + the paragraph beside it).
"""

from __future__ import annotations

import math
from typing import Any

from backend.config import FigureSettings
from backend.retrieval.figure_search import QueryIntent
from backend.retrieval.textutil import content_keywords, keywords, rarity_weights, weighted_overlap


def _closeness(chunk: dict[str, Any], fig: dict[str, Any]) -> float:
    """0..1: how close a text chunk is to a picture in the document."""
    if chunk.get("doc_id") != fig.get("doc_id") or chunk.get("element") == "figure":
        return 0.0
    c_page, f_page = chunk.get("page"), fig.get("page")
    if c_page is None or f_page is None:
        return 0.0
    if c_page == f_page:
        c_blk, f_blk = chunk.get("block_idx"), fig.get("block_idx")
        if c_blk is not None and f_blk is not None:
            return 0.4 + 0.6 * math.exp(-abs(int(c_blk) - int(f_blk)) / 8.0)
        return 0.7
    if abs(int(c_page) - int(f_page)) == 1 and chunk.get("section_id") and chunk.get("section_id") == fig.get("section_id"):
        return 0.35
    return 0.0


def link_figures(
    question: str,
    intent: QueryIntent,
    chunks: list[dict[str, Any]],
    store: Any,
    settings: FigureSettings,
    top_chunks: int = 5,
) -> list[dict[str, Any]]:
    """Pictures that are near the best text hits AND whose own text shares the question's rare words."""
    if not (intent.mentions_visual or intent.wants_images) or not settings.enabled:
        return []
    terms = content_keywords(question)
    if not terms:
        return []
    hits = [c for c in chunks if c.get("element") != "figure"][:top_chunks]
    # description chunks that were retrieved point at their own picture directly
    direct = {(c.get("doc_id"), c.get("figure_id")) for c in chunks if c.get("element") == "figure"}
    doc_ids = list(dict.fromkeys([c.get("doc_id") for c in hits if c.get("doc_id")] + [d for d, _f in direct if d]))

    scored: list[dict[str, Any]] = []
    for doc_id in doc_ids:
        figures = store.list_figures(doc_id)
        if not figures:
            continue
        weights = rarity_weights([f["text"] for f in figures])
        # the question's most distinctive words (e.g. "mother"); a picture must contain at least one of them,
        # otherwise common words alone ("red", "hood", "wearing") would match half the book
        known_terms = {t for t in terms if t in weights}
        top = max((weights[t] for t in known_terms), default=0.0)
        distinctive = {t for t in known_terms if weights[t] >= 0.75 * top}
        for fig in figures:
            if not (distinctive & keywords(fig["text"])):
                continue
            overlap = weighted_overlap(terms, fig["text"], weights)
            near = max((_closeness(c, fig) * (1.0 - 0.08 * rank) for rank, c in enumerate(hits)), default=0.0)
            if (doc_id, fig.get("figure_id")) in direct:
                near = max(near, 0.8)
            if near <= 0 or overlap < settings.min_keyword_overlap:
                continue
            scored.append(dict(fig, match="linked", overlap=round(overlap, 3), score=round(0.65 * overlap + 0.35 * near, 3)))
    scored.sort(key=lambda r: -r["score"])
    if not scored:
        return []
    best = scored[0]["score"]
    return [r for r in scored if r["score"] >= 0.7 * best][: max(1, settings.max_images)]


def pinned_figures(history: list[dict[str, Any]], store: Any, limit: int = 2) -> list[dict[str, Any]]:
    """Pictures shown in the most recent assistant turn - what "this picture" / "she" probably refers to."""
    last = next((m for m in reversed(history) if m.get("role") == "assistant" and m.get("images")), None)
    if last is None:
        return []
    found: list[dict[str, Any]] = []
    for ref in list(last["images"])[:limit]:
        doc_id, _sep, figure_id = str(ref).partition(":")
        if not doc_id or not figure_id:
            continue
        record = store.get_figure(doc_id, figure_id)
        if record is not None:
            found.append(dict(record, match="pinned", distance=None, score=0.5))
    return found
