from __future__ import annotations

import logging

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.config import Settings, get_settings
from backend.llm.chat import answer_query
from backend.llm.rewrite import needs_context, normalize_history, standalone_question
from backend.retrieval.embedder import embed
from backend.retrieval.figure_links import link_figures, pinned_figures
from backend.retrieval.figure_rank import allowed_stories, filter_by_story, story_key, verify_with_answer
from backend.retrieval.figure_search import (
    IMAGE_NOT_FOUND_MESSAGE,
    NO_IMAGES_INDEXED_MESSAGE,
    analyze_question,
    build_image_reply,
    figure_context_chunks,
    figures_from_description_chunks,
    find_figures,
    to_image_ref,
    treat_show_as_picture_request,
)
from backend.retrieval.rerank import expand_with_neighbors, rerank
from backend.retrieval.store import ChromaStore, get_store


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/query", tags=["query"])


class HistoryItem(BaseModel):
    """One earlier chat message, sent by the page so follow-up questions have context."""

    role: Literal["user", "assistant"]
    content: str = ""
    images: list[str] = Field(default_factory=list)   # ids ("doc:figure") of pictures shown with that answer


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    history: list[HistoryItem] = Field(default_factory=list)
    k: int | None = Field(default=None, ge=1, le=20)
    mode: str = Field(default="normal")  # "normal" (research assistant) or "simple" (plain-language tutor)


class ImageRef(BaseModel):
    id: str
    doc_id: str
    figure_id: str
    filename: str
    page: int | None = None
    kind: str = "unknown"
    caption: str | None = None
    url: str
    match: str = "semantic"
    score: float = 0.0


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    images: list[ImageRef] = Field(default_factory=list)


def _sources(chunks: list[dict[str, object]]) -> list[str]:
    sources: list[str] = []
    for chunk in chunks:
        filename = str(chunk.get("filename", "")).strip()
        if filename and filename not in sources:
            sources.append(filename)
    return sources


@router.post("", response_model=QueryResponse)
async def query_knowledge_base(
    request: QueryRequest,
    settings: Settings = Depends(get_settings),
    store: ChromaStore = Depends(get_store),
) -> QueryResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Question cannot be empty")

    try:
        history = normalize_history(request.history, settings.retrieval.history_turns)
        # "What is she wearing?" -> "What is Little Red Riding Hood's mother wearing?" (when it is a follow-up)
        standalone = await standalone_question(question, history, settings.llm)
        question_embedding = (await embed([standalone], settings.embeddings))[0]
        intent = analyze_question(standalone)
        if settings.figures.enabled:
            try:
                intent = treat_show_as_picture_request(intent, store)
            except Exception:  # noqa: BLE001
                logger.exception("Could not classify the request; treating it as a normal question")
        max_images = max(1, settings.figures.max_images)

        figures: list[dict[str, object]] = []   # pictures found by asking for them / by meaning
        if settings.figures.enabled:
            try:
                figures = find_figures(standalone, intent, question_embedding, store, settings.figures)
            except Exception:  # noqa: BLE001 - a picture-search problem must never break text answers
                logger.exception("Image lookup failed; continuing with a text-only answer")

        k = request.k or settings.retrieval.top_k
        pool = store.query(question_embedding, max(k, settings.retrieval.candidate_pool))
        ranked = rerank(standalone, pool, k)

        # Pictures that sit next to the best-matching text and share the question's rare words.
        linked: list[dict[str, object]] = []
        pinned: list[dict[str, object]] = []
        if settings.figures.enabled:
            try:
                linked = link_figures(standalone, intent, ranked, store, settings.figures)
                if intent.mentions_visual and needs_context(question, history):
                    pinned = pinned_figures(history, store)
            except Exception:  # noqa: BLE001
                logger.exception("Could not link pictures to the retrieved text")

        # Stay inside the story the text evidence comes from (a princess must not be shown for Little Red Riding Hood).
        allowed: set[str] | None = None
        if settings.figures.enabled and settings.figures.story_filter:
            try:
                known = {key for f in store.list_figures() if (key := story_key(f))}
                allowed = allowed_stories(standalone, ranked, known)
                figures, linked, pinned = (filter_by_story(g, allowed) for g in (figures, linked, pinned))
            except Exception:  # noqa: BLE001
                logger.exception("Story check failed; continuing without it")

        def merge(*groups: list[dict[str, object]]) -> list[dict[str, object]]:
            for group in groups:
                exact = [f for f in group if f.get("match") == "number"]
                if exact:
                    return exact[:max_images]  # "Fig. 3" is exact: add nothing else
            seen: set = set()
            merged: list[dict[str, object]] = []
            for group in groups:
                for fig in group:
                    key = (fig["doc_id"], fig["figure_id"])
                    if key not in seen:
                        seen.add(key)
                        merged.append(fig)
            return merged[:max_images]

        if intent.wants_images and not intent.wants_text:
            # "Show me X": the picture is the answer. No LLM call, so nothing can be invented.
            figures = merge(linked, figures)
            if figures:
                answer = build_image_reply(figures)
            elif store.figure_counts():
                answer = IMAGE_NOT_FOUND_MESSAGE
            else:
                answer = NO_IMAGES_INDEXED_MESSAGE
            sources = _sources(figures)
        else:
            chunks = expand_with_neighbors(ranked, store, settings.retrieval.expand_neighbors)
            described = (
                figures_from_description_chunks(ranked, store, settings.figures) if settings.figures.enabled else []
            )
            # A picture that sits next to the matching text AND shares the question's rare words is the most
            # precise evidence; when there is one, a broad semantic match is not added on top of it.
            # Pictures from the previous turn are only a fallback ("what is she wearing?" with no other clue);
            # they must never ride along with a question that already names its subject.
            described = filter_by_story(described, allowed)
            figures = merge(linked) if linked else (merge(figures, described) or merge(pinned))
            context = chunks + figure_context_chunks(figures)
            answer = await answer_query(
                question, context, settings.llm, mode=request.mode, history=history, standalone=standalone
            )
            # Re-check the chosen pictures against what was actually answered.
            if settings.figures.enabled and settings.figures.verify_with_answer and figures:
                figures = await verify_with_answer(
                    standalone, answer, figures, store, embed, settings.embeddings, settings.figures
                )
            if intent.wants_images and not figures:
                answer = f"{answer}\n\n({IMAGE_NOT_FOUND_MESSAGE})"
            sources = _sources(context)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to answer query")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to answer query: {exc}",
        ) from exc

    return QueryResponse(answer=answer, sources=sources, images=[to_image_ref(f) for f in figures])
