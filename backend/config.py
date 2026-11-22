from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.yaml"


@dataclass(frozen=True)
class LlmSettings:
    model: str
    base_url: str
    temperature: float
    max_tokens: int


@dataclass(frozen=True)
class EmbeddingSettings:
    model: str
    base_url: str


@dataclass(frozen=True)
class RetrievalSettings:
    chunk_size: int
    chunk_overlap: int
    top_k: int
    chunking: str = "window"          # window (fixed character windows) | sentence (never cuts a sentence in half); config.yaml selects sentence
    context_headers: bool = True      # embed each chunk together with its document / section / page
    candidate_pool: int = 24          # candidates fetched from the vector index before re-ranking down to top_k
    expand_neighbors: int = 3         # also read the chunk before and after each of the N best hits
    history_turns: int = 6            # earlier chat turns the assistant can see


@dataclass(frozen=True)
class StorageSettings:
    documents_dir: Path
    chroma_dir: Path
    chroma_collection: str
    figures_dir: Path | None = None  # where cropped images live; defaults to <data>/figures


@dataclass(frozen=True)
class ServerSettings:
    host: str
    port: int


@dataclass(frozen=True)
class FigureSettings:
    """Image retrieval: detect pictures in PDFs, index them, and show them in chat."""

    enabled: bool = True
    describe_mode: str = "off"            # off | uncaptioned | all  (local vision model descriptions)
    vlm_model: str = "qwen2.5vl:3b"       # any Ollama vision model
    vlm_base_url: str = ""                # empty -> reuse llm.base_url
    vlm_timeout_s: float = 240.0
    max_images: int = 1                   # images returned per answer
    semantic_max_distance: float = 0.40   # no shared keywords: accept a match only this close (cosine distance)
    min_keyword_overlap: float = 0.34     # share of the question's keywords found in the figure text
    describe_prompt: str = "detailed"     # detailed (people, colours, text, labels) | brief (2-3 sentences)
    vlm_max_px: int = 768                 # longest side sent to the vision model (smaller = faster)
    index_descriptions: bool = True       # also store descriptions as searchable text so ordinary questions find them
    story_filter: bool = True             # a picture must belong to the same story/section as the text that answered
    verify_with_answer: bool = True       # re-check the chosen pictures against the generated answer
    answer_margin: float = 0.85           # keep a picture only if it matches the answer at least this well vs the best


@dataclass(frozen=True)
class OcrSettings:
    """Text recognition for scanned PDF pages that have no text layer (needs the Tesseract program)."""

    enabled: bool = True
    language: str = "eng"
    dpi: int = 300
    tesseract_cmd: str = ""               # empty -> auto-detect (PATH, then common Windows folders)


@dataclass(frozen=True)
class StructureSettings:
    """Chapter / section detection for PDFs (see backend/ingestion/structure.py)."""

    enabled: bool = True
    use_outline: bool = True              # trust the PDF's own bookmarks when present
    max_heading_words: int = 16
    min_heading_size_ratio: float = 1.15  # heading font size / body font size
    max_levels: int = 4


@dataclass(frozen=True)
class Settings:
    llm: LlmSettings
    embeddings: EmbeddingSettings
    retrieval: RetrievalSettings
    storage: StorageSettings
    server: ServerSettings
    figures: FigureSettings = field(default_factory=FigureSettings)
    structure: StructureSettings = field(default_factory=StructureSettings)
    ocr: OcrSettings = field(default_factory=OcrSettings)

    @property
    def figures_root(self) -> Path:
        return self.storage.figures_dir or (self.storage.chroma_dir.parent / "figures")


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


def _read_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("config.yaml must contain a mapping at the top level")
    return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data = _read_config()
    llm = data.get("llm", {})
    embeddings = data.get("embeddings", {})
    retrieval = data.get("retrieval", {})
    storage = data.get("storage", {})
    server = data.get("server", {})
    figures = data.get("figures", {}) or {}
    figure_defaults = FigureSettings()
    structure = data.get("structure", {}) or {}
    structure_defaults = StructureSettings()
    ocr = data.get("ocr", {}) or {}
    ocr_defaults = OcrSettings()

    return Settings(
        llm=LlmSettings(
            model=str(llm["model"]),
            base_url=str(llm["base_url"]).rstrip("/"),
            temperature=float(llm.get("temperature", 0.1)),
            max_tokens=int(llm.get("max_tokens", 2048)),
        ),
        embeddings=EmbeddingSettings(
            model=str(embeddings["model"]),
            base_url=str(embeddings["base_url"]).rstrip("/"),
        ),
        retrieval=RetrievalSettings(
            chunk_size=int(retrieval.get("chunk_size", 512)),
            chunk_overlap=int(retrieval.get("chunk_overlap", 64)),
            top_k=int(retrieval.get("top_k", 5)),
            chunking=str(retrieval.get("chunking", "sentence")).lower(),
            context_headers=bool(retrieval.get("context_headers", True)),
            candidate_pool=int(retrieval.get("candidate_pool", 24)),
            expand_neighbors=int(retrieval.get("expand_neighbors", 3)),
            history_turns=int(retrieval.get("history_turns", 6)),
        ),
        storage=StorageSettings(
            documents_dir=_project_path(str(storage.get("documents_dir", "data/documents"))),
            chroma_dir=_project_path(str(storage.get("chroma_dir", "data/chroma_db"))),
            chroma_collection=str(storage.get("chroma_collection", "scurelocalai")),
            figures_dir=_project_path(str(storage.get("figures_dir", "data/figures"))),
        ),
        server=ServerSettings(
            host=str(server.get("host", "127.0.0.1")),
            port=int(server.get("port", 8000)),
        ),
        figures=FigureSettings(
            enabled=bool(figures.get("enabled", figure_defaults.enabled)),
            describe_mode=str(figures.get("describe_mode", figure_defaults.describe_mode)).lower(),
            vlm_model=str(figures.get("vlm_model", figure_defaults.vlm_model)),
            vlm_base_url=str(figures.get("vlm_base_url", figure_defaults.vlm_base_url)).rstrip("/"),
            vlm_timeout_s=float(figures.get("vlm_timeout_s", figure_defaults.vlm_timeout_s)),
            max_images=int(figures.get("max_images", figure_defaults.max_images)),
            semantic_max_distance=float(figures.get("semantic_max_distance", figure_defaults.semantic_max_distance)),
            min_keyword_overlap=float(figures.get("min_keyword_overlap", figure_defaults.min_keyword_overlap)),
            describe_prompt=str(figures.get("describe_prompt", figure_defaults.describe_prompt)).lower(),
            vlm_max_px=int(figures.get("vlm_max_px", figure_defaults.vlm_max_px)),
            index_descriptions=bool(figures.get("index_descriptions", figure_defaults.index_descriptions)),
            story_filter=bool(figures.get("story_filter", figure_defaults.story_filter)),
            verify_with_answer=bool(figures.get("verify_with_answer", figure_defaults.verify_with_answer)),
            answer_margin=float(figures.get("answer_margin", figure_defaults.answer_margin)),
        ),
        structure=StructureSettings(
            enabled=bool(structure.get("enabled", structure_defaults.enabled)),
            use_outline=bool(structure.get("use_outline", structure_defaults.use_outline)),
            max_heading_words=int(structure.get("max_heading_words", structure_defaults.max_heading_words)),
            min_heading_size_ratio=float(structure.get("min_heading_size_ratio", structure_defaults.min_heading_size_ratio)),
            max_levels=int(structure.get("max_levels", structure_defaults.max_levels)),
        ),
        ocr=OcrSettings(
            enabled=bool(ocr.get("enabled", ocr_defaults.enabled)),
            language=str(ocr.get("language", ocr_defaults.language)),
            dpi=int(ocr.get("dpi", ocr_defaults.dpi)),
            tesseract_cmd=str(ocr.get("tesseract_cmd", ocr_defaults.tesseract_cmd)),
        ),
    )


def ensure_storage_dirs(settings: Settings | None = None) -> None:
    resolved = settings or get_settings()
    resolved.storage.documents_dir.mkdir(parents=True, exist_ok=True)
    resolved.storage.chroma_dir.mkdir(parents=True, exist_ok=True)
    resolved.figures_root.mkdir(parents=True, exist_ok=True)
