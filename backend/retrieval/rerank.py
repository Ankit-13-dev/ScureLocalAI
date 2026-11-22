"""Re-rank vector-search hits with a keyword check, then add neighbouring chunks.

Why: nearest-vector search alone often ranks a chunk that merely *sounds* related above the
chunk that literally contains the words of the question ("her mother ... wearing").  Blending
meaning (embedding distance) with shared words is cheap and fixes most of those misses.
"""

from __future__ import annotations

from typing import Any

from backend.retrieval.textutil import keywords, overlap_ratio


def rerank(question: str, chunks: list[dict[str, Any]], k: int, keyword_weight: float = 0.35) -> list[dict[str, Any]]:
    """Return the best ``k`` chunks by 0.65 * semantic similarity + 0.35 * keyword overlap."""
    terms = keywords(question)
    scored = []
    for position, chunk in enumerate(chunks):
        distance = chunk.get("distance")
        similarity = 0.0 if distance is None else max(0.0, 1.0 - float(distance))
        haystack = f"{chunk.get('text', '')} {chunk.get('section_path') or ''}"
        overlap = overlap_ratio(terms, haystack)
        score = (1.0 - keyword_weight) * similarity + keyword_weight * overlap
        scored.append((score, -position, dict(chunk, rerank_score=round(score, 4), keyword_overlap=round(overlap, 3))))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[: max(1, k)]]


def expand_with_neighbors(chunks: list[dict[str, Any]], store: Any, top_n: int) -> list[dict[str, Any]]:
    """Add the chunk before and after each of the ``top_n`` best hits (same document), in reading order.

    A hit such as "One day, her mother said: ..." often needs the sentence before it to say who "her"
    is; the neighbours supply that context.  Image-description chunks are not expanded.
    """
    if top_n <= 0 or not chunks:
        return chunks
    seen = {(c.get("doc_id"), c.get("chunk_index")) for c in chunks}
    wanted: list[tuple[str, int]] = []
    for chunk in chunks[:top_n]:
        doc_id, index = chunk.get("doc_id"), chunk.get("chunk_index")
        if not doc_id or index is None or chunk.get("element") == "figure":
            continue
        for neighbour in (int(index) - 1, int(index) + 1):
            if neighbour >= 0 and (doc_id, neighbour) not in seen:
                seen.add((doc_id, neighbour))
                wanted.append((doc_id, neighbour))
    extra = store.get_chunks(wanted) if wanted else []
    merged = list(chunks) + [dict(c, neighbor=True) for c in extra]

    def order(c: dict[str, Any]) -> tuple:
        return (str(c.get("doc_id")), c.get("page") or 0, c.get("chunk_index") if c.get("chunk_index") is not None else 0)

    # keep the ranked hits first, but place each neighbour right next to the hit that pulled it in
    primary = {(c.get("doc_id"), c.get("chunk_index")): rank for rank, c in enumerate(chunks)}
    result: list[dict[str, Any]] = []
    for chunk in sorted(chunks, key=lambda c: primary[(c.get("doc_id"), c.get("chunk_index"))]):
        result.append(chunk)
    for chunk in sorted((c for c in merged if c.get("neighbor")), key=order):
        result.append(chunk)
    return result
