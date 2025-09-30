from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List

from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CorpusConfig
from .nlp_utils import sentence_tokenize

LOGGER = logging.getLogger(__name__)


class CorpusIngestionPipeline:
    """Load and chunk documents from a configured corpus."""

    def __init__(
        self,
        corpus: CorpusConfig,
        chunk_size: int = 600,
        chunk_overlap: int = 120,
        encoding: str = "utf-8",
    ) -> None:
        self.corpus = corpus
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = encoding

    def load_documents(self) -> List[Document]:
        documents: List[Document] = []
        for file_path in self._iter_files():
            try:
                text = file_path.read_text(encoding=self.encoding)
            except UnicodeDecodeError:
                LOGGER.warning("Skipping file with unsupported encoding: %s", file_path)
                continue

            if not text.strip():
                LOGGER.debug("Skipping empty document: %s", file_path)
                continue

            sentences = sentence_tokenize(text)
            normalized_content = "\n".join(sentences)

            metadata = {
                "source": str(file_path.resolve()),
                "corpus": self.corpus.name,
                **self.corpus.metadata,
            }
            doc = Document(page_content=normalized_content, metadata=metadata)
            documents.append(doc)
        LOGGER.info("Loaded %d documents from %s", len(documents), self.corpus.source_dir)
        return documents

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True,
        )
        chunks = splitter.split_documents(documents)
        for idx, chunk in enumerate(chunks):
            chunk.metadata = dict(chunk.metadata)
            chunk.metadata["chunk_id"] = idx
            chunk.metadata.setdefault("chunk_size", len(chunk.page_content))
            if "start_index" in chunk.metadata:
                chunk.metadata.setdefault("chunk_start", chunk.metadata["start_index"])
        LOGGER.info("Generated %d chunks from %d source documents", len(chunks), len(documents))
        return chunks

    def run(self) -> List[Document]:
        return self.chunk_documents(self.load_documents())

    def _iter_files(self) -> Iterable[Path]:
        for extension in self.corpus.file_types:
            yield from self.corpus.source_dir.rglob(f"*{extension}")
