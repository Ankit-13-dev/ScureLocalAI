"""End-to-end: upload a PDF -> pictures are indexed -> chat returns the right image file."""

import hashlib
import math
import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("chromadb")
pytest.importorskip("fastapi")
pytest.importorskip("pymupdf")
pytest.importorskip("cv2")

from fastapi.testclient import TestClient  # noqa: E402

from backend.config import (  # noqa: E402
    EmbeddingSettings,
    LlmSettings,
    RetrievalSettings,
    ServerSettings,
    Settings,
    StorageSettings,
    get_settings,
)
from backend.ingestion.Visualizing import build_selftest_pdf  # noqa: E402
from tests.pdf_builders import make_figure_book, make_picture_book_spreads, make_story_pdf, make_two_stories_pdf  # noqa: E402
from backend.main import app  # noqa: E402
from backend.retrieval.store import ChromaStore, get_store  # noqa: E402


def hash_embedding(text: str, dims: int = 256) -> list[float]:
    """Stand-in for nomic-embed-text: hashed bag-of-words, so similar wording -> similar vector."""
    vec = [0.0] * dims
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % dims] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


@pytest.fixture()
def client(tmp_path: Path, monkeypatch):
    settings = Settings(
        llm=LlmSettings("qwen3:4b", "http://localhost:11434", 0.1, 128),
        embeddings=EmbeddingSettings("nomic-embed-text", "http://localhost:11434"),
        retrieval=RetrievalSettings(512, 64, 5),
        storage=StorageSettings(tmp_path / "documents", tmp_path / "chroma", "test", tmp_path / "figures"),
        server=ServerSettings("127.0.0.1", 8000),
    )
    store = ChromaStore(settings)

    async def fake_embed(texts, _settings=None):
        return [hash_embedding(t) for t in texts]

    calls: list[str] = []
    modes: list[str] = []
    histories: list[list] = []
    standalones: list = []

    async def fake_answer(question, chunks, _settings=None, mode="normal", history=None, standalone=None):
        calls.append(question)
        modes.append(mode)
        histories.append(history or [])
        standalones.append(standalone)
        return "LLM ANSWER"

    monkeypatch.setattr("backend.ingestion.pipeline.embed", fake_embed)
    monkeypatch.setattr("backend.ingestion.figures.embed", fake_embed)
    monkeypatch.setattr("backend.routers.query.embed", fake_embed)
    monkeypatch.setattr("backend.routers.query.answer_query", fake_answer)

    # The question-rewrite step would call Ollama; use the rule-based fallback instead (same code path as a failed call).
    from backend.llm.rewrite import heuristic_standalone, needs_context

    async def fake_standalone(question, history, _settings=None):
        return heuristic_standalone(question, history) if needs_context(question, history) else question

    monkeypatch.setattr("backend.routers.query.standalone_question", fake_standalone)

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_store] = lambda: store
    test_client = TestClient(app)
    test_client.llm_calls = calls  # type: ignore[attr-defined]
    test_client.llm_modes = modes  # type: ignore[attr-defined]
    test_client.llm_histories = histories  # type: ignore[attr-defined]
    test_client.llm_standalones = standalones  # type: ignore[attr-defined]
    test_client.settings = settings  # type: ignore[attr-defined]
    test_client.store = store  # type: ignore[attr-defined]
    yield test_client
    app.dependency_overrides.clear()


@pytest.fixture()
def demo_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "demo paper.pdf"
    build_selftest_pdf(path)
    return path


def upload(client: TestClient, path: Path) -> dict:
    response = client.post("/api/documents", files={"file": (path.name, path.read_bytes(), "application/pdf")})
    assert response.status_code == 201, response.text
    return response.json()


def ask(client: TestClient, question: str) -> dict:
    response = client.post("/api/query", json={"question": question})
    assert response.status_code == 200, response.text
    return response.json()


def test_upload_indexes_pictures_and_lists_them(client, demo_pdf) -> None:
    result = upload(client, demo_pdf)

    assert result["chunks"] > 0
    assert result["figures"] == 7
    documents = client.get("/api/documents").json()
    assert documents[0]["figures"] == 7
    assert len(client.get("/api/figures").json()) == 7


def test_show_me_a_figure_by_number_returns_the_image_file(client, demo_pdf) -> None:
    upload(client, demo_pdf)

    body = ask(client, "Show me Figure 3")

    assert len(body["images"]) == 1
    image = body["images"][0]
    assert image["page"] == 2 and image["kind"] == "photo"
    assert "landscape photograph" in body["answer"]
    assert client.llm_calls == []  # the picture is the answer; the LLM was not involved

    png = client.get(image["url"])
    assert png.status_code == 200
    assert png.headers["content-type"] == "image/png"
    assert png.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_show_me_by_description(client, demo_pdf) -> None:
    upload(client, demo_pdf)

    body = ask(client, "can you provide me the photograph of the landscape")

    assert body["images"] and body["images"][0]["kind"] == "photo"
    assert client.llm_calls == []


def test_request_for_something_that_is_not_indexed_is_refused_honestly(client, demo_pdf) -> None:
    upload(client, demo_pdf)

    body = ask(client, "show me a picture of a bird")

    assert body["images"] == []
    assert "could not find a matching image" in body["answer"]
    assert "cannot create new images" in body["answer"]


def test_question_about_a_figure_gets_llm_answer_plus_the_picture(client, demo_pdf) -> None:
    upload(client, demo_pdf)

    body = ask(client, "What does Figure 3 show?")

    assert body["answer"].startswith("LLM ANSWER")
    assert [i["page"] for i in body["images"]] == [2]


def test_plain_text_questions_get_no_images(client, demo_pdf) -> None:
    upload(client, demo_pdf)

    body = ask(client, "What is the capital of France?")

    assert body["images"] == []
    assert body["answer"] == "LLM ANSWER"


def test_image_endpoint_rejects_bad_and_unknown_ids(client, demo_pdf) -> None:
    doc = upload(client, demo_pdf)

    assert client.get("/api/figures/not-a-doc/p001_f01/image").status_code == 404
    assert client.get(f"/api/figures/{doc['id']}/..%2F..%2Fsecret/image").status_code in (400, 404)
    assert client.get(f"/api/figures/{doc['id']}/p999_f99/image").status_code == 404


def test_delete_removes_images_from_index_and_disk(client, demo_pdf) -> None:
    doc = upload(client, demo_pdf)
    url = ask(client, "Show me Figure 3")["images"][0]["url"]
    figures_dir = client.settings.figures_root / doc["id"]
    assert figures_dir.exists()

    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204

    assert not figures_dir.exists()
    assert client.get(url).status_code == 404
    assert client.get("/api/figures").json() == []
    assert "No images have been indexed" in ask(client, "show me the diagram")["answer"]


def test_rescan_restores_pictures_of_documents_uploaded_earlier(client, demo_pdf) -> None:
    doc = upload(client, demo_pdf)
    client.store.delete_figures(doc["id"])
    shutil.rmtree(client.settings.figures_root / doc["id"])
    assert client.get("/api/figures").json() == []

    report = client.post("/api/documents/rescan-images").json()

    assert report["images"] == 7
    assert len(client.get("/api/figures").json()) == 7


def test_text_ingestion_survives_a_failing_image_step(client, demo_pdf, monkeypatch) -> None:
    async def boom(*args, **kwargs):
        raise RuntimeError("vision stack exploded")

    monkeypatch.setattr("backend.ingestion.pipeline.ingest_figures", boom)

    result = upload(client, demo_pdf)

    assert result["chunks"] > 0 and result["figures"] == 0


def test_text_only_files_are_unaffected(client, tmp_path) -> None:
    note = tmp_path / "note.txt"
    note.write_text("Alpha beta gamma.", encoding="utf-8")

    response = client.post("/api/documents", files={"file": ("note.txt", note.read_bytes(), "text/plain")})

    assert response.status_code == 201
    assert response.json()["figures"] == 0
    assert ask(client, "What is alpha?")["images"] == []


def test_upload_stores_section_info_for_chunks_and_images(client, tmp_path) -> None:
    pdf = make_figure_book(tmp_path / "figbook.pdf")
    doc = upload(client, pdf)

    chunk_meta = client.store.collection.get(where={"doc_id": doc["id"]}, include=["metadatas"])["metadatas"]
    assert chunk_meta and all("section_title" in m for m in chunk_meta)
    assert {m["section_title"] for m in chunk_meta} == {"1 Introduction", "2 Results"}

    (figure,) = client.store.list_figures(doc["id"])
    assert figure["section_title"] == "1 Introduction" and figure["section_path"] == "1 Introduction"
    assert "Section: 1 Introduction" in figure["text"]

    # chat still answers, and retrieved chunks now carry their section
    body = ask(client, "What happened to the glacier front?")
    assert body["answer"] == "LLM ANSWER"


def test_structure_failure_never_blocks_indexing(client, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("backend.ingestion.pipeline.safe_extract_structure", lambda *a, **k: None)
    monkeypatch.setattr("backend.ingestion.figures.safe_extract_structure", lambda *a, **k: None)
    doc = upload(client, make_figure_book(tmp_path / "figbook.pdf"))

    assert doc["chunks"] > 0 and doc["figures"] == 1
    meta = client.store.collection.get(where={"doc_id": doc["id"]}, include=["metadatas"])["metadatas"]
    assert all("section_id" not in m for m in meta)
    assert "section_path" not in client.store.list_figures(doc["id"])[0] or not client.store.list_figures(doc["id"])[0]["section_path"]


# ------------------------------------------------------------------ simple (tutor) mode
def test_mode_is_passed_to_the_language_model(client) -> None:
    ask(client, "What is the capital of France?")
    response = client.post("/api/query", json={"question": "What is photosynthesis?", "mode": "simple"})

    assert response.status_code == 200
    assert client.llm_modes == ["normal", "simple"]


# ------------------------------------------------- image descriptions as searchable text
@pytest.fixture()
def describing_client(client, monkeypatch):
    """Same app, but with the vision model 'on' and its replies stubbed."""
    from dataclasses import replace

    from backend.config import FigureSettings

    settings = replace(client.settings, figures=FigureSettings(describe_mode="all", semantic_max_distance=0.7))
    app.dependency_overrides[get_settings] = lambda: settings
    client.settings = settings

    async def fake_describe(self, image_png, context=None):
        return "PEOPLE: 3 children wearing GREEN tops stand in a classroom. OBJECTS: a blackboard."

    monkeypatch.setattr("backend.llm.vision.VisionDescriber.describe", fake_describe)
    return client


def _description_chunks(client, doc_id):
    got = client.store.collection.get(where={"$and": [{"doc_id": doc_id}, {"element": "figure"}]}, include=["documents", "metadatas"])
    return got["documents"], got["metadatas"]


def test_descriptions_become_searchable_text_and_are_stored_with_the_picture(describing_client, tmp_path) -> None:
    client = describing_client
    doc = upload(client, make_figure_book(tmp_path / "figbook.pdf"))

    texts, metas = _description_chunks(client, doc["id"])
    assert len(texts) == 1 and "3 children wearing GREEN tops" in texts[0]
    assert metas[0]["element"] == "figure" and metas[0]["figure_id"].startswith("p001")
    (figure,) = client.store.list_figures(doc["id"])
    assert "3 children wearing GREEN tops" in figure["description"]

    documents = client.get("/api/documents").json()
    chunk_total = len(client.store.collection.get(where={"doc_id": doc["id"]})["ids"])
    assert documents[0]["chunks"] == chunk_total - 1 == doc["chunks"]   # descriptions are not counted as text chunks


def test_a_question_answered_from_a_description_shows_that_picture(describing_client, tmp_path) -> None:
    client = describing_client
    upload(client, make_figure_book(tmp_path / "figbook.pdf"))

    body = ask(client, "3 children wearing GREEN tops in a classroom with a blackboard")

    assert body["answer"].startswith("LLM ANSWER")
    assert [i["page"] for i in body["images"]] == [1]
    assert body["images"][0]["match"] in ("description", "semantic", "linked")
    assert client.get(body["images"][0]["url"]).status_code == 200


def test_rescan_replaces_descriptions_instead_of_duplicating_them(describing_client, tmp_path) -> None:
    client = describing_client
    doc = upload(client, make_figure_book(tmp_path / "figbook.pdf"))

    client.post("/api/documents/rescan-images")
    client.post("/api/documents/rescan-images")

    assert len(_description_chunks(client, doc["id"])[0]) == 1


def test_deleting_a_document_removes_its_description_chunks(describing_client, tmp_path) -> None:
    client = describing_client
    doc = upload(client, make_figure_book(tmp_path / "figbook.pdf"))

    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204

    assert _description_chunks(client, doc["id"])[0] == []


def test_description_failure_leaves_text_and_pictures_intact(client, tmp_path, monkeypatch) -> None:
    from dataclasses import replace

    from backend.config import FigureSettings

    settings = replace(client.settings, figures=FigureSettings(describe_mode="all"))
    app.dependency_overrides[get_settings] = lambda: settings

    def refuse(request):
        import httpx

        return httpx.Response(404, json={"error": "model not found"})

    import httpx

    real = httpx.AsyncClient
    monkeypatch.setattr("backend.llm.vision.httpx.AsyncClient", lambda **kw: real(transport=httpx.MockTransport(refuse), **kw))

    doc = upload(client, make_figure_book(tmp_path / "figbook.pdf"))

    assert doc["chunks"] > 0 and doc["figures"] == 1
    assert _description_chunks(client, doc["id"])[0] == []


# ------------------------------------------- stories: linking text and pictures, conversation memory
@pytest.fixture()
def story_client(describing_client, monkeypatch):
    """Vision stub that, like the real model did, does NOT say 'mother': the link has to come from the text."""

    async def describe(self, image_png, context=None):
        if context and re.search(r"\bmother\b", context.lower()):   # whole word: "grandmother" must not match
            return "PEOPLE: a woman wearing a light blue blouse and a white apron stands beside a girl in a red hood."
        return "PEOPLE: none. OBJECTS: a large brown wolf with sharp teeth."

    monkeypatch.setattr("backend.llm.vision.VisionDescriber.describe", describe)
    return describing_client


def _mother_figure(client, doc_id) -> str:
    figures = client.store.list_figures(doc_id)
    (mother,) = [f for f in figures if "light blue blouse" in f["description"]]
    return mother["figure_id"]


def test_picture_beside_the_paragraph_about_her_mother_is_returned(story_client, tmp_path) -> None:
    client = story_client
    doc = upload(client, make_story_pdf(tmp_path / "story.pdf"))
    assert doc["figures"] == 2
    mother_id = _mother_figure(client, doc["id"])

    body = ask(client, "what her mother is wearing")

    assert [i["figure_id"] for i in body["images"]] == [mother_id]       # not the wolf picture
    assert body["images"][0]["match"] == "linked"
    assert client.get(body["images"][0]["url"]).status_code == 200
    # the paragraph beside the picture was stored with the picture's description
    texts, _ = _description_chunks(client, doc["id"])
    assert any("her mother said" in t and "light blue blouse" in t for t in texts)


def test_a_question_about_the_wolf_gets_the_wolf_picture_not_the_mothers(story_client, tmp_path) -> None:
    client = story_client
    doc = upload(client, make_story_pdf(tmp_path / "story.pdf"))
    mother_id = _mother_figure(client, doc["id"])

    body = ask(client, "what does the wolf look like")

    assert body["images"] and mother_id not in [i["figure_id"] for i in body["images"]]


def test_follow_up_question_carries_the_conversation(story_client, tmp_path) -> None:
    client = story_client
    upload(client, make_story_pdf(tmp_path / "story.pdf"))
    history = [
        {"role": "user", "content": "who is Little Red Riding Hood's mother?"},
        {"role": "assistant", "content": "She is the girl's mother.\n\nSources:\n- story.pdf"},
    ]

    response = client.post("/api/query", json={"question": "what is she wearing?", "history": history})

    assert response.status_code == 200
    assert [m["role"] for m in client.llm_histories[-1]] == ["user", "assistant"]
    assert "Sources:" not in client.llm_histories[-1][1]["content"]
    assert "who is Little Red Riding Hood's mother?" in client.llm_standalones[-1]     # resolved before searching
    assert response.json()["images"], "the follow-up should still find the mother's picture"


def test_picture_shown_last_turn_is_remembered(story_client, tmp_path) -> None:
    client = story_client
    doc = upload(client, make_story_pdf(tmp_path / "story.pdf"))
    mother_id = _mother_figure(client, doc["id"])
    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Here she is.", "images": [f"{doc['id']}:{mother_id}"]},
    ]

    body = client.post("/api/query", json={"question": "what is she wearing?", "history": history}).json()

    assert mother_id in [i["figure_id"] for i in body["images"]]


def test_bad_history_role_is_rejected(client) -> None:
    response = client.post("/api/query", json={"question": "hi", "history": [{"role": "robot", "content": "x"}]})
    assert response.status_code == 422


def test_reindex_rebuilds_every_document_without_duplicates(story_client, tmp_path) -> None:
    client = story_client
    doc = upload(client, make_story_pdf(tmp_path / "story.pdf"))
    before = len(client.store.collection.get(where={"doc_id": doc["id"]})["ids"])

    report = client.post("/api/documents/reindex").json()
    client.post("/api/documents/reindex")

    assert [d["filename"] for d in report["documents"]] == ["story.pdf"] and report["documents"][0]["images"] == 2
    assert len(client.store.collection.get(where={"doc_id": doc["id"]})["ids"]) == before
    assert len(client.store.list_figures(doc["id"])) == 2


def test_reindex_reports_a_missing_original_file(story_client, tmp_path) -> None:
    client = story_client
    doc = upload(client, make_story_pdf(tmp_path / "story.pdf"))
    for path in client.settings.storage.documents_dir.glob(f"{doc['id']}_*"):
        path.unlink()

    report = client.post("/api/documents/reindex").json()

    assert report["documents"][0]["error"] == "original file not found"
    assert client.store.collection.get(where={"doc_id": doc["id"]})["ids"]   # the old index is left untouched


def test_pictures_from_the_previous_answer_do_not_ride_along(story_client, tmp_path) -> None:
    """Regression: after a wolf picture was shown, 'what is her mother wearing' also returned the wolf picture."""
    client = story_client
    doc = upload(client, make_story_pdf(tmp_path / "story.pdf"))
    mother_id = _mother_figure(client, doc["id"])
    (wolf,) = [f for f in client.store.list_figures(doc["id"]) if "wolf" in f["description"]]
    history = [
        {"role": "user", "content": "show me the wolf"},
        {"role": "assistant", "content": "Here is the wolf.", "images": [f"{doc['id']}:{wolf['figure_id']}"]},
    ]

    body = client.post("/api/query", json={"question": "what is her mother wearing", "history": history}).json()

    assert [i["figure_id"] for i in body["images"]] == [mother_id]


# ------------------------------------------- two stories: a picture must come from the right story
@pytest.fixture()
def two_story_client(describing_client, monkeypatch):
    async def describe(self, image_png, context=None):
        if context and "Snow White" in context:
            return "PEOPLE: a young woman with red lips wearing a blue dress and a little gold crown."
        return "PEOPLE: a little girl wearing a red hooded cloak and a brown dress."

    monkeypatch.setattr("backend.llm.vision.VisionDescriber.describe", describe)
    return describing_client


def _figure_of(client, doc_id, needle) -> str:
    (match,) = [f for f in client.store.list_figures(doc_id) if needle in f["description"]]
    return match["figure_id"]


def test_princess_from_the_other_story_is_not_shown_for_little_red_riding_hood(two_story_client, tmp_path) -> None:
    """Regression: the Snow White picture was returned as Little Red Riding Hood (shared words 'little', 'red')."""
    client = two_story_client
    doc = upload(client, make_two_stories_pdf(tmp_path / "two.pdf"))
    hood = _figure_of(client, doc["id"], "red hooded cloak")

    body = ask(client, "what is Little Red Riding Hood wearing")

    assert [i["figure_id"] for i in body["images"]] == [hood]


def test_the_story_filter_is_what_keeps_the_princess_out(two_story_client, tmp_path) -> None:
    """Same question with the filter and the answer check switched off: the princess comes back (the bug)."""
    from dataclasses import replace

    client = two_story_client
    doc = upload(client, make_two_stories_pdf(tmp_path / "two.pdf"))
    princess = _figure_of(client, doc["id"], "gold crown")
    loose = replace(client.settings, figures=replace(client.settings.figures, story_filter=False, verify_with_answer=False))
    app.dependency_overrides[get_settings] = lambda: loose

    body = ask(client, "what is Little Red Riding Hood wearing")

    assert princess in [i["figure_id"] for i in body["images"]]


def test_a_question_naming_snow_white_gets_the_princess(two_story_client, tmp_path) -> None:
    client = two_story_client
    doc = upload(client, make_two_stories_pdf(tmp_path / "two.pdf"))
    princess = _figure_of(client, doc["id"], "gold crown")

    body = ask(client, "what is Snow White wearing")

    assert [i["figure_id"] for i in body["images"]] == [princess]


def test_picture_book_illustrations_follow_the_title_on_the_facing_page(describing_client, monkeypatch, tmp_path) -> None:
    """Regression with the real layout: the Snow White illustration sits on the left page, BEFORE its title, and used
    to be filed (and shown) as 'Little Red Riding Hood'."""
    client = describing_client
    descriptions = iter([
        "PEOPLE: a little girl wearing a red hooded cloak and a brown dress.",
        "PEOPLE: a young woman with red lips wearing a blue dress and a little gold crown.",
    ])

    async def describe(self, image_png, context=None):
        return next(descriptions)

    monkeypatch.setattr("backend.llm.vision.VisionDescriber.describe", describe)
    doc = upload(client, make_picture_book_spreads(tmp_path / "book.pdf"))
    by_story = {f["section_title"]: f for f in client.store.list_figures(doc["id"])}

    assert set(by_story) == {"Little Red Riding Hood", "Snow White and the Seven Dwarfs"}
    assert "Section: Snow White and the Seven Dwarfs" in by_story["Snow White and the Seven Dwarfs"]["text"]

    hood = ask(client, "what is Little Red Riding Hood wearing")
    snow = ask(client, "what is Snow White wearing")

    assert [i["figure_id"] for i in hood["images"]] == [by_story["Little Red Riding Hood"]["figure_id"]]
    assert [i["figure_id"] for i in snow["images"]] == [by_story["Snow White and the Seven Dwarfs"]["figure_id"]]
