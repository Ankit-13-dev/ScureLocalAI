"""Make a follow-up question self-contained using the earlier chat turns.

"What is she wearing?" means nothing to a search index.  After a conversation about Little Red
Riding Hood's mother it should become "What is Little Red Riding Hood's mother wearing?".  The
rewritten question is used for retrieval and image search; the assistant also still sees the
original conversation when it answers.

The local chat model does the rewrite (one short call, only when the question looks like a
follow-up).  If that call fails, a rule-based fallback appends the previous question instead, so a
conversation never breaks because of it.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from backend.config import LlmSettings, get_settings


logger = logging.getLogger(__name__)

# words that usually point back at something said earlier
REFERENCE_WORDS = re.compile(
    r"\b(he|she|him|her|hers|his|it|its|they|them|their|theirs|this|that|these|those|there|then|"
    r"former|latter|same|other|another|also|too|again)\b",
    re.IGNORECASE,
)
_SOURCES_TAIL = re.compile(r"\n\s*Sources:\s*[\s\S]*$", re.IGNORECASE)

REWRITE_PROMPT = (
    "Rewrite the user's LAST message as one standalone question that can be understood without the "
    "conversation. Replace pronouns and vague references (she, her, it, they, this picture, the other "
    "one, the second image) with the specific people, things or topics they refer to in the conversation. "
    "Keep the meaning and the language. If the message is already standalone, repeat it unchanged. "
    "Output ONLY the question - no explanation, no quotes."
)


def normalize_history(items: list[Any] | None, max_turns: int = 6, max_chars: int = 1500) -> list[dict[str, Any]]:
    """Keep the last ``max_turns`` turns (2 messages each), tidy the text, drop empty entries."""
    cleaned: list[dict[str, Any]] = []
    for item in items or []:
        role = getattr(item, "role", None) or (item.get("role") if isinstance(item, dict) else None)
        content = getattr(item, "content", None) if not isinstance(item, dict) else item.get("content")
        images = getattr(item, "images", None) if not isinstance(item, dict) else item.get("images")
        if role not in ("user", "assistant"):
            continue
        text = _SOURCES_TAIL.sub("", str(content or "")).strip()
        if not text:
            continue
        cleaned.append({"role": role, "content": text[:max_chars], "images": list(images or [])})
    return cleaned[-max(0, max_turns) * 2 :] if max_turns > 0 else []


def needs_context(question: str, history: list[dict[str, Any]]) -> bool:
    """Does this question probably depend on what was said before?"""
    if not history:
        return False
    return bool(REFERENCE_WORDS.search(question)) or len(question.split()) <= 5


def heuristic_standalone(question: str, history: list[dict[str, Any]]) -> str:
    """Fallback (used only when the model call fails): attach the previous user question so the search
    still sees the topic - but only if the new question has no subject of its own.

    "what is she wearing?" has nothing to search for, so the earlier question is added.
    "what is her mother wearing?" already names its subject ("mother"); adding an unrelated earlier
    question ("show me the wolf") would drag the wolf back in, so it is left alone.
    """
    from backend.retrieval.textutil import GENERIC_VISUAL, keywords

    if keywords(question) - GENERIC_VISUAL:
        return question
    previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    if not previous:
        return question
    return f"{question} (regarding: {previous[:240]})"


def _conversation_text(history: list[dict[str, Any]]) -> str:
    lines = []
    for message in history[-6:]:
        who = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{who}: {message['content'][:400]}")
    return "\n".join(lines)


def _clean_reply(reply: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL | re.IGNORECASE).strip()
    text = text.splitlines()[0].strip() if text else ""
    text = re.sub(r"^(standalone question|rewritten question|question)\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip().strip('"').strip()


async def standalone_question(
    question: str,
    history: list[dict[str, Any]],
    settings: LlmSettings | None = None,
) -> str:
    """Return a self-contained version of ``question`` (the question itself when no rewrite is needed)."""
    if not needs_context(question, history):
        return question
    resolved = settings or get_settings().llm
    payload = {
        "model": resolved.model,
        "stream": False,
        "messages": [
            {"role": "system", "content": REWRITE_PROMPT},
            {"role": "user", "content": f"Conversation so far:\n{_conversation_text(history)}\n\nLast message: {question}"},
        ],
        "options": {"temperature": 0.0, "num_predict": 120},
    }
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(f"{resolved.base_url}/api/chat", json=payload)
            response.raise_for_status()
            rewritten = _clean_reply(str(response.json()["message"]["content"]))
    except Exception as exc:  # noqa: BLE001 - never let the rewrite break a conversation
        logger.warning("Question rewrite failed (%s); using the rule-based fallback", exc)
        return heuristic_standalone(question, history)
    if not rewritten or len(rewritten) > 500:
        return heuristic_standalone(question, history)
    return rewritten
