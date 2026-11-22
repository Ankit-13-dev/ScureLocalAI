import asyncio

from backend.config import EmbeddingSettings, FigureSettings
from backend.retrieval.figure_rank import (
    allowed_stories,
    filter_by_story,
    is_refusal,
    story_key,
    verify_with_answer,
)

EMB = EmbeddingSettings("nomic-embed-text", "http://localhost:11434")


def rec(figure_id, story, text="x", match="semantic", section_id="s1", doc="d1"):
    return {"doc_id": doc, "figure_id": figure_id, "section_id": section_id, "section_path": f"{story} > Part One" if story else "",
            "text": text, "match": match}


# ----------------------------------------------------------------------------- stories
def test_story_key_is_the_top_level_section_in_lower_case() -> None:
    assert story_key(rec("a", "Little Red Riding Hood")) == "little red riding hood"
    assert story_key(rec("a", "Little Red Riding Hood", section_id="s000")) is None      # unstructured / before any heading
    assert story_key({"section_id": "s1", "section_path": ""}) is None


KNOWN = {"little red riding hood", "snow white and the seven dwarfs"}


def test_a_story_named_in_the_question_wins() -> None:
    chunks = [{"section_id": "s9", "section_path": "Snow White and the Seven Dwarfs", "rerank_score": 0.9}]

    assert allowed_stories("what is Little Red Riding Hood wearing", chunks, KNOWN) == {"little red riding hood"}
    assert allowed_stories("compare Snow White and Little Red Riding Hood", [], KNOWN) == KNOWN
    assert allowed_stories("what colour is Snow White's dress", [], KNOWN) == {"snow white and the seven dwarfs"}   # partial title


def test_otherwise_the_stories_of_the_best_text_evidence_are_allowed() -> None:
    chunks = [
        {"section_id": "s1", "section_path": "Little Red Riding Hood", "rerank_score": 0.9},
        {"section_id": "s1", "section_path": "Little Red Riding Hood", "rerank_score": 0.8},
        {"section_id": "s9", "section_path": "Snow White and the Seven Dwarfs", "rerank_score": 0.1},   # <25 % of the evidence
    ]

    assert allowed_stories("what is her mother wearing", chunks, KNOWN) == {"little red riding hood"}


def test_no_structure_means_no_constraint() -> None:
    assert allowed_stories("anything", [{"section_id": "s000", "section_path": "", "rerank_score": 1.0}], set()) is None
    assert allowed_stories("anything", [], KNOWN) is None


def test_filter_drops_other_stories_but_keeps_exact_numbers_and_unknown_story() -> None:
    figures = [rec("a", "Little Red Riding Hood"), rec("b", "Snow White and the Seven Dwarfs"),
               rec("c", "Snow White and the Seven Dwarfs", match="number"), rec("d", "", section_id="s000")]

    kept = filter_by_story(figures, {"little red riding hood"})

    assert [f["figure_id"] for f in kept] == ["a", "c", "d"]
    assert filter_by_story(figures, None) == figures


# ----------------------------------------------------------------------------- answer check
class Store:
    def __init__(self, texts, embeddings):
        self.texts, self.embeddings = texts, embeddings

    def list_figures(self, doc_id=None, limit=None):
        return [rec(k, "s", t) for k, t in self.texts.items()]

    def get_figure_embeddings(self, keys):
        return {key: self.embeddings[key[1]] for key in keys if key[1] in self.embeddings}


def embed_fn(vector):
    async def fn(texts, settings=None):
        return [vector for _ in texts]
    return fn


def test_picture_that_matches_the_answer_clearly_worse_is_dropped() -> None:
    store = Store({"mother": "mother light blue blouse apron", "princess": "princess blue dress crown palace"},
                  {"mother": [1.0, 0.0], "princess": [0.2, 0.9]})
    figures = [rec("mother", "s", store.texts["mother"]), rec("princess", "s", store.texts["princess"])]

    kept = asyncio.run(verify_with_answer("what is her mother wearing", "Her mother wears a light blue blouse and an apron.",
                                          figures, store, embed_fn([1.0, 0.05]), EMB, FigureSettings()))

    assert [f["figure_id"] for f in kept] == ["mother"]
    assert kept[0]["answer_score"] > 0


def test_similar_pictures_are_both_kept_and_the_margin_is_configurable() -> None:
    store = Store({"a": "wolf brown fur forest", "b": "wolf grey fur forest"}, {"a": [1.0, 0.0], "b": [0.97, 0.1]})
    figures = [rec("a", "s", store.texts["a"]), rec("b", "s", store.texts["b"])]
    args = ("the wolf in the forest", "The wolf has fur and lives in the forest.", figures, store, embed_fn([1.0, 0.0]), EMB)

    assert len(asyncio.run(verify_with_answer(*args, FigureSettings()))) == 2
    assert len(asyncio.run(verify_with_answer(*args, FigureSettings(answer_margin=0.999)))) == 1


def test_a_refusal_shows_no_picture_and_exact_numbers_are_never_checked() -> None:
    store = Store({"a": "x"}, {"a": [1.0, 0.0]})
    fig = rec("a", "s", "x")
    refusal = "I could not find relevant information in the knowledge base."

    assert is_refusal(refusal) and not is_refusal("Her mother wears a blue blouse.")
    assert asyncio.run(verify_with_answer("q", refusal, [fig], store, embed_fn([1.0, 0.0]), EMB, FigureSettings())) == []
    exact = rec("a", "s", "x", match="number")
    assert asyncio.run(verify_with_answer("q", refusal, [exact], store, embed_fn([1.0, 0.0]), EMB, FigureSettings())) == [exact]


def test_a_failing_embedding_call_keeps_the_pictures_as_they_were() -> None:
    async def boom(texts, settings=None):
        raise RuntimeError("ollama is down")

    fig = rec("a", "s", "x")

    assert asyncio.run(verify_with_answer("q", "an answer", [fig], Store({"a": "x"}, {}), boom, EMB, FigureSettings())) == [fig]
