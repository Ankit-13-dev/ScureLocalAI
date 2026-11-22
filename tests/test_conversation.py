import asyncio

import httpx
import pytest

from backend.config import LlmSettings
from backend.llm import rewrite
from backend.llm.chat import answer_query


LLM = LlmSettings(model="qwen3:4b", base_url="http://localhost:11434", temperature=0.0, max_tokens=64)


def turns(*pairs):
    out = []
    for role, text in pairs:
        out.append({"role": role, "content": text, "images": []})
    return out


# ----------------------------------------------------------------- history handling
def test_normalize_history_keeps_recent_turns_and_drops_sources_and_empties() -> None:
    raw = [{"role": "user", "content": f"q{i}"} for i in range(10)] + [
        {"role": "assistant", "content": "The answer.\n\nSources:\n- book.pdf", "images": ["d:f1"]},
        {"role": "assistant", "content": "   "},
        {"role": "system", "content": "ignore"},
    ]
    kept = rewrite.normalize_history(raw, max_turns=2)

    assert len(kept) == 4                                   # 2 turns = 4 messages
    assert kept[-1] == {"role": "assistant", "content": "The answer.", "images": ["d:f1"]}
    assert all(m["role"] in ("user", "assistant") and m["content"] for m in kept)
    assert rewrite.normalize_history(None) == [] and rewrite.normalize_history(raw, max_turns=0) == []


@pytest.mark.parametrize(
    "question, expected",
    [
        ("what is she wearing?", True),
        ("show me that picture", True),
        ("And the wolf?", True),                      # very short
        ("What did the huntsman do with the Queen's orders in the forest?", False),
    ],
)
def test_needs_context_only_for_follow_up_like_questions(question, expected) -> None:
    history = turns(("user", "who is the mother?"), ("assistant", "She is Little Red Riding Hood's mother."))
    assert rewrite.needs_context(question, history) is expected
    assert rewrite.needs_context(question, []) is False          # nothing earlier -> nothing to resolve


def test_heuristic_fallback_adds_the_previous_user_question() -> None:
    history = turns(("user", "who is the mother?"), ("assistant", "..."))
    assert "who is the mother?" in rewrite.heuristic_standalone("what is she wearing?", history)
    assert rewrite.heuristic_standalone("hello", []) == "hello"


def test_heuristic_fallback_leaves_a_question_that_names_its_subject_alone() -> None:
    history = turns(("user", "show me the wolf"), ("assistant", "Here it is."))

    assert rewrite.heuristic_standalone("what is her mother wearing", history) == "what is her mother wearing"


# ----------------------------------------------------------------- the rewrite call
def _patch_llm(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr("backend.llm.rewrite.httpx.AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


def test_standalone_question_uses_the_model_and_cleans_its_reply(monkeypatch) -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.read().decode()
        return httpx.Response(200, json={"message": {"content": "<think>x</think>Standalone question: What is the mother wearing?\nextra"}})

    _patch_llm(monkeypatch, handler)
    history = turns(("user", "who is the mother?"), ("assistant", "Little Red Riding Hood's mother."))

    result = asyncio.run(rewrite.standalone_question("what is she wearing?", history, LLM))

    assert result == "What is the mother wearing?"
    assert "who is the mother?" in seen["body"] and "what is she wearing?" in seen["body"]


def test_standalone_question_skips_the_model_when_not_needed(monkeypatch) -> None:
    _patch_llm(monkeypatch, lambda request: pytest.fail("the model must not be called"))
    question = "What did the huntsman do with the Queen's orders in the forest?"

    assert asyncio.run(rewrite.standalone_question(question, turns(("user", "hi"), ("assistant", "hello")), LLM)) == question
    assert asyncio.run(rewrite.standalone_question("she?", [], LLM)) == "she?"


def test_standalone_question_falls_back_when_the_model_fails(monkeypatch) -> None:
    _patch_llm(monkeypatch, lambda request: httpx.Response(500))
    history = turns(("user", "who is the mother?"), ("assistant", "..."))

    result = asyncio.run(rewrite.standalone_question("what is she wearing?", history, LLM))

    assert result.startswith("what is she wearing?") and "who is the mother?" in result


# ----------------------------------------------------------------- the answer call sees the conversation
def test_answer_query_sends_earlier_turns_and_the_standalone_question(monkeypatch) -> None:
    sent = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"message": {"content": "ok"}}

    class FakeAsyncClient:
        def __init__(self, *a, **k) -> None:
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a) -> None:
            return None

        async def post(self, url, json=None, **kw):
            sent["messages"] = json["messages"]
            return FakeResponse()

    monkeypatch.setattr("backend.llm.chat.httpx.AsyncClient", FakeAsyncClient)
    history = turns(("user", "who is the mother?"), ("assistant", "Her mother."))
    chunks = [{"text": "Her mother wears a blue blouse.", "filename": "b.pdf", "page": 5, "section_path": "Little Red Riding Hood"}]

    asyncio.run(answer_query("what is she wearing?", chunks, LLM, history=history, standalone="What is the mother wearing?"))

    roles = [m["role"] for m in sent["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert sent["messages"][-1]["content"] == "what is she wearing?"
    system = sent["messages"][0]["content"]
    assert "made self-contained: What is the mother wearing?" in system
    assert "section: Little Red Riding Hood" in system and "[Image on page" in system   # guide + section shown
