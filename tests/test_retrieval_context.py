import pytest

from backend.config import FigureSettings
from backend.ingestion.chunker import chunk_text, chunk_text_smart, embedding_text, make_chunks, split_sentences
from backend.ingestion.figures import _nearby_text
from backend.retrieval.figure_links import link_figures, pinned_figures
from backend.retrieval.figure_search import analyze_question
from backend.retrieval.rerank import expand_with_neighbors, rerank
from backend.retrieval.textutil import keywords, rarity_weights, weighted_overlap

STORY = (
    "Long long ago, in a small house near the forest, there lived a little girl with her mother. "
    "Her name was Little Red Riding Hood. One day, her mother said: “Grandma is sick. She’s in bed. "
    "Go to her house.” Little Red Riding Hood immediately set out. But in the forest, she met a hungry Wolf."
)


# ------------------------------------------------------------------ sentence-aware chunking
def test_sentences_are_never_cut_in_half() -> None:
    chunks = chunk_text_smart([STORY], chunk_size=140, overlap=40)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk["text"]) <= 140
        assert chunk["text"][0].isupper() or chunk["text"][0] in "“\"("       # starts at a sentence start
        assert chunk["text"].rstrip()[-1] in '.!?”"'                         # ends at a sentence end
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_each_chunk_carries_the_previous_sentence_as_overlap() -> None:
    chunks = chunk_text_smart([STORY], chunk_size=140, overlap=60)

    for earlier, later in zip(chunks, chunks[1:]):
        last_sentence = split_sentences(earlier["text"])[-1]
        assert last_sentence in later["text"]


def test_spread_page_numbers_are_dropped_and_pages_stay_separate() -> None:
    chunks = chunk_text_smart(["8 9 Long long ago there lived a girl.", "", "Page three text."], 200, 20)

    assert chunks[0]["text"].startswith("Long long ago") and chunks[0]["page"] == 1
    assert chunks[1]["page"] == 3
    assert chunk_text_smart(["2024 was a good year."], 200, 20)[0]["text"].startswith("2024")  # a real number stays


def test_overlong_sentence_is_split_on_words() -> None:
    chunks = chunk_text_smart([" ".join(["word"] * 100)], chunk_size=50, overlap=10)

    assert len(chunks) > 2 and all(len(c["text"]) <= 50 for c in chunks)


def test_invalid_settings_are_rejected_and_make_chunks_honours_the_setting() -> None:
    with pytest.raises(ValueError):
        chunk_text_smart(["x"], 10, 10)

    class R:
        chunk_size, chunk_overlap = 140, 40
        chunking = "window"

    assert make_chunks([STORY], R()) == chunk_text([STORY], 140, 40)
    R.chunking = "sentence"
    assert make_chunks([STORY], R()) == chunk_text_smart([STORY], 140, 40)


def test_embedding_text_adds_location_but_leaves_the_chunk_alone() -> None:
    chunk = {"text": "Her mother said hello.", "page": 5, "section_path": "Little Red Riding Hood"}

    assert embedding_text(chunk, "short-stories.pdf").startswith("[short stories | Little Red Riding Hood | page 5]\n")
    assert embedding_text(chunk, "short-stories.pdf", enabled=False) == "Her mother said hello."
    assert chunk["text"] == "Her mother said hello."


# ------------------------------------------------------------------ keywords / re-ranking
def test_keywords_ignore_filler_and_plurals() -> None:
    assert keywords("What are the wolves wearing in the pictures?") == {"wolve", "wearing"}
    assert "mother" in keywords("her mother") and "her" not in keywords("her mother")


def test_rerank_prefers_the_chunk_that_contains_the_questions_words() -> None:
    chunks = [
        {"text": "The queen looked into the mirror.", "distance": 0.30, "chunk_index": 0},
        {"text": "Her mother said: take the basket to grandma.", "distance": 0.40, "chunk_index": 1},
    ]

    ranked = rerank("what did her mother say", chunks, k=1)

    assert ranked[0]["chunk_index"] == 1 and ranked[0]["keyword_overlap"] >= 0.5


class FakeChunkStore:
    def __init__(self, texts):
        self.texts = texts

    def get_chunks(self, wanted):
        return [
            {"text": self.texts[i], "doc_id": d, "chunk_index": i, "page": 1, "filename": "b.pdf", "distance": None, "element": None}
            for d, i in wanted
            if i in self.texts
        ]


def test_neighbours_are_added_after_the_hits_and_not_for_image_chunks() -> None:
    store = FakeChunkStore({0: "before", 1: "hit", 2: "after", 6: "img-neighbour"})
    hits = [
        {"text": "hit", "doc_id": "d", "chunk_index": 1, "page": 1},
        {"text": "[Image]", "doc_id": "d", "chunk_index": 900000, "page": 1, "element": "figure"},
    ]

    result = expand_with_neighbors(hits, store, top_n=2)

    assert [c["text"] for c in result] == ["hit", "[Image]", "before", "after"]
    assert expand_with_neighbors(hits, store, top_n=0) == hits


# ------------------------------------------------------------------ text near a picture
def test_nearby_text_rebuilds_a_paragraph_stored_line_by_line() -> None:
    lines = ["Long long ago a girl lived with her mother.", "One day, her mother said:", "Go to Grandma's house."]
    blocks = [(60, 60 + 14 * i, 400, 72 + 14 * i, line, i, 0) for i, line in enumerate(lines)]
    blocks.append((60, 400, 400, 412, "A different paragraph far below the picture.", 9, 0))
    picture = (150, 120, 450, 300)

    nearby = _nearby_text(blocks, picture, None)

    assert nearby.startswith("Long long ago") and "her mother said" in nearby and nearby.count("Go to Grandma") == 1
    assert "different paragraph" not in nearby


def test_nearby_text_ignores_blocks_far_away_and_strips_page_numbers() -> None:
    blocks = [(60, 10, 400, 22, "Far away title text.", 0, 0), (60, 150, 400, 162, "8 9 Beside the picture.", 1, 0)]

    assert _nearby_text(blocks, (60, 170, 400, 300), None) == "Beside the picture."


# ------------------------------------------------------------------ linking text and pictures
def fig(figure_id, page, text, block, doc="d1", section="s1"):
    return {"doc_id": doc, "figure_id": figure_id, "page": page, "block_idx": block, "text": text, "section_id": section,
            "filename": "b.pdf", "kind": "photo", "caption": ""}


class FigStore:
    def __init__(self, figures):
        self.figures = figures

    def list_figures(self, doc_id=None, limit=None):
        return [f for f in self.figures if doc_id in (None, f["doc_id"])]

    def get_figure(self, doc_id, figure_id):
        return next((dict(f) for f in self.figures if f["doc_id"] == doc_id and f["figure_id"] == figure_id), None)


MOTHER = fig("p005_f02", 5, "The text next to this picture says: lived with her mother. What the picture shows: Teacher wearing a light blue blouse", 51)
WOLF = fig("p005_f01", 5, "The text next to this picture says: she met a hungry Wolf. What the picture shows: a girl wearing a red cloak", 51)
FAR = fig("p016_f01", 16, "Grandmother wearing a pink dress with a mother-of-pearl button", 900, section="s9")
HITS = [{"doc_id": "d1", "page": 5, "block_idx": 45, "section_id": "s1", "text": "her mother said", "chunk_index": 6}]


def test_picture_next_to_the_matching_text_with_the_rare_word_is_linked() -> None:
    q = "what is her mother wearing"
    linked = link_figures(q, analyze_question(q), HITS, FigStore([MOTHER, WOLF, FAR]), FigureSettings())

    assert [f["figure_id"] for f in linked] == ["p005_f02"]       # not the wolf picture (also "wearing"), not the far one


def test_common_words_alone_never_link_a_picture() -> None:
    q = "what is the wolf wearing"
    linked = link_figures(q, analyze_question(q), HITS, FigStore([MOTHER, WOLF]), FigureSettings())

    assert [f["figure_id"] for f in linked] == ["p005_f01"]


def test_questions_without_a_visual_aspect_link_nothing() -> None:
    q = "what did her mother say"
    assert link_figures(q, analyze_question(q), HITS, FigStore([MOTHER]), FigureSettings()) == []
    assert link_figures("what is her mother wearing", analyze_question("what is her mother wearing"), HITS, FigStore([MOTHER]), FigureSettings(enabled=False)) == []


def test_pictures_from_the_last_answer_are_pinned() -> None:
    history = [
        {"role": "assistant", "content": "x", "images": ["d1:p005_f02", "d1:nope"]},
        {"role": "user", "content": "and she?", "images": []},
    ]
    pinned = pinned_figures(history, FigStore([MOTHER]))

    assert [f["figure_id"] for f in pinned] == ["p005_f02"] and pinned[0]["match"] == "pinned"
    assert pinned_figures([{"role": "user", "content": "hi", "images": []}], FigStore([MOTHER])) == []


def test_rarity_weights_make_common_words_cheap() -> None:
    weights = rarity_weights([MOTHER["text"], WOLF["text"], FAR["text"]])
    terms = keywords("mother wearing")

    assert weights["mother"] > weights["wearing"]
    assert weighted_overlap(terms, MOTHER["text"], weights) > weighted_overlap(terms, WOLF["text"], weights)
