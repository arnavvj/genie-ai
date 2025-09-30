from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Iterable, Tuple

from chromadb.config import Settings
from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

os.environ.setdefault("CHROMADB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "0")

LOGGER = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_SETTINGS = Settings(anonymized_telemetry=False)


def build_chroma_index(
    documents: Iterable[Document],
    persist_dir: Path | str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = "genie-ai-phase1",
    reset: bool = True,
) -> Tuple[Chroma, dict]:
    """Create (or refresh) a Chroma vector store from prepared documents."""

    persist_path = Path(persist_dir)
    if reset and persist_path.exists():
        shutil.rmtree(persist_path)
        LOGGER.info("Removed existing Chroma directory at %s", persist_path)
    persist_path.mkdir(parents=True, exist_ok=True)

    embedder = HuggingFaceEmbeddings(model_name=embedding_model, show_progress=True)
    vector_store = Chroma(
        collection_name=collection_name,
        persist_directory=str(persist_path),
        embedding_function=embedder,
        client_settings=CHROMA_SETTINGS,
    )

    vector_store.add_documents(list(documents))
    vector_store.persist()

    metadata = {
        "collection_name": collection_name,
        "persist_directory": str(persist_path.resolve()),
        "embedding_model": embedding_model,
        "num_documents": vector_store._collection.count(),
    }
    LOGGER.info(
        "Built Chroma index '%s' with %d documents using %s",
        collection_name,
        metadata["num_documents"],
        embedding_model,
    )
    return vector_store, metadata


def load_chroma_index(
    persist_dir: Path | str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = "genie-ai-phase1",
) -> Chroma:
    """Load an existing Chroma index."""

    persist_path = Path(persist_dir)
    if not persist_path.exists():
        raise FileNotFoundError(
            f"Chroma directory not found at {persist_path}. Run the build script first."
        )

    embedder = HuggingFaceEmbeddings(model_name=embedding_model, show_progress=True)
    return Chroma(
        collection_name=collection_name,
        persist_directory=str(persist_path),
        embedding_function=embedder,
        client_settings=CHROMA_SETTINGS,
    )
