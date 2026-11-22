"""Decide which candidate pictures really belong to an answer.

Two checks that need *understanding of the document*, not just matching words:

1. STORY / SECTION CONSISTENCY - a picture must come from the same story (top-level section) as the
   text that answered the question.  A princess from the second story must not be shown as "Little Red
   Riding Hood" just because both pictures mention "little" and "red".
2. ANSWER CHECK - after the answer has been written, each candidate picture is compared with
   "question + answer" (by meaning, using the stored picture embeddings, and by rare shared words);
   pictures that match clearly worse than the best candidate are dropped.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Awaitable, Callable

from backend.config import EmbeddingSettings, FigureSettings
from backend.retrieval.textutil import cosine, keywords, rarity_weights, tfidf_cosine


logger = logging.getLogger(__name__)

REFUSAL_MARKERS = ("could not find relevant information", "couldn't find this in your uploaded notes")


def story_key(record: dict[str, Any]) -> str | None:
    """The top-level section ("story" / chapter) a chunk or picture belongs to, or None if unknown."""
    if record.get("section_id") in (None, "", "s000"):
        return None
    path = str(record.get("section_path") or "").strip()
    return path.split(" > ")[0].strip().lower() if path else None


def _named_in_question(key: str, question: str) -> bool:
    """Does the question name this story?  (a run of >=2 content words of the title appears in it)"""
    words = re.findall(r"[a-z0-9]+", key.lower())
    haystack = " " + " ".join(re.findall(r"[a-z0-9]+", question.lower())) + " "
    for size in range(len(words), 1, -1):
        for start in range(len(words) - size + 1):
            gram = words[start : start + size]
            if len(keywords(" ".join(gram))) >= 2 and f" {' '.join(gram)} " in haystack:
                return True
    return False


def allowed_stories(question: str, chunks: list[dict[str, Any]], known_stories: set[str]) -> set[str] | None:
    """Stories the answer may show pictures from.  ``None`` means "no constraint" (no usable structure)."""
    named = {key for key in known_stories if _named_in_question(key, question)}
    if named:
        return named
    weights: dict[str, float] = {}
    for chunk in chunks[:6]:
        key = story_key(chunk)
        if not key:
            continue
        score = chunk.get("rerank_score")
        if score is None:
            distance = chunk.get("distance")
            score = 1.0 if distance is None else max(0.05, 1.0 - float(distance))
        weights[key] = weights.get(key, 0.0) + float(score)
    total = sum(weights.values())
    if total <= 0:
        return None
    allowed = {key for key, weight in weights.items() if weight / total >= 0.25}
    return allowed or None


def filter_by_story(figures: list[dict[str, Any]], allowed: set[str] | None) -> list[dict[str, Any]]:
    """Drop pictures from other stories.  Exact "Fig. N" lookups and pictures of unstructured documents stay."""
    if not allowed:
        return figures
    return [f for f in figures if f.get("match") == "number" or story_key(f) is None or story_key(f) in allowed]


def is_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


async def verify_with_answer(
    question: str,
    answer: str,
    figures: list[dict[str, Any]],
    store: Any,
    embed_fn: Callable[..., Awaitable[list[list[float]]]],
    embedding_settings: EmbeddingSettings,
    settings: FigureSettings,
) -> list[dict[str, Any]]:
    """Keep only the candidate pictures that match the generated answer about as well as the best one."""
    if not figures:
        return figures
    exact = [f for f in figures if f.get("match") == "number"]
    if exact:
        return exact
    if is_refusal(answer):
        return []                      # the assistant found nothing: showing a picture would be a guess
    if len(figures) == 1 and not settings.verify_with_answer:
        return figures

    target = f"{question}\n{answer}"[:1500]
    try:
        doc_ids = list(dict.fromkeys(f["doc_id"] for f in figures))
        pool = [f for doc in doc_ids for f in store.list_figures(doc)] or figures
        weights = rarity_weights([f["text"] for f in pool])
        vector = (await embed_fn([target], embedding_settings))[0]
        keys = [(f["doc_id"], f["figure_id"]) for f in figures]
        stored = store.get_figure_embeddings(keys)
    except Exception:  # noqa: BLE001 - verification is an extra safeguard, never a reason to fail
        logger.exception("Could not check the pictures against the answer; keeping them as found")
        return figures

    scores: dict[tuple[str, str], float] = {}
    for fig in figures:
        key = (fig["doc_id"], fig["figure_id"])
        lexical = tfidf_cosine(target, fig["text"], weights)
        semantic = cosine(vector, stored[key]) if key in stored else None
        scores[key] = lexical if semantic is None else 0.6 * max(0.0, semantic) + 0.4 * lexical
    best = max(scores.values())
    if best <= 0:
        return figures
    kept = [f for f in figures if scores[(f["doc_id"], f["figure_id"])] >= settings.answer_margin * best]
    for fig in kept:
        fig["answer_score"] = round(scores[(fig["doc_id"], fig["figure_id"])], 3)
    return kept
