from __future__ import annotations

import logging
from typing import Dict, List, Sequence, Tuple

from pydantic import PrivateAttr
import numpy as np
from langchain.schema import Document
from langchain.schema.retriever import BaseRetriever
from rank_bm25 import BM25Okapi

from .nlp_utils import word_tokenize

LOGGER = logging.getLogger(__name__)


class BM25Retriever(BaseRetriever):
    """Fast sparse retriever using BM25 over document chunks."""

    _tokenized_corpus: List[List[str]] = PrivateAttr()
    _bm25: BM25Okapi = PrivateAttr()

    def __init__(self, documents: Sequence[Document], k: int = 4) -> None:
        super().__init__()
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "documents", list(documents))
        tokenized = [word_tokenize(doc.page_content) for doc in self.documents]
        object.__setattr__(self, "_tokenized_corpus", tokenized)
        object.__setattr__(self, "_bm25", BM25Okapi(tokenized))

    def _get_relevant_documents(self, query: str) -> List[Document]:
        scored = self.get_scored_documents(query, self.k)
        return [doc for doc, _ in scored]

    def get_scored_documents(self, query: str, top_k: int | None = None) -> List[Tuple[Document, float]]:
        """Return top documents along with their BM25 scores."""

        tokens = word_tokenize(query)
        scores = self._bm25.get_scores(tokens)
        if scores.size == 0:
            return []
        k = top_k or self.k
        top_indices = np.argsort(scores)[::-1][:k]
        results: List[Tuple[Document, float]] = []
        for idx in top_indices:
            doc = self.documents[int(idx)]
            score = float(scores[int(idx)])
            results.append((doc, score))
        return results


class HybridRetriever(BaseRetriever):
    """Combine dense vector search with BM25 through score fusion."""

    def __init__(
        self,
        vector_store,
        bm25_retriever: BM25Retriever,
        alpha: float = 0.5,
        k: int = 4,
    ) -> None:
        super().__init__()
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be within [0, 1]")
        object.__setattr__(self, "vector_store", vector_store)
        object.__setattr__(self, "bm25_retriever", bm25_retriever)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "k", k)

    def _get_relevant_documents(self, query: str) -> List[Document]:
        top_k = self.k
        dense_hits = self.vector_store.similarity_search_with_score(query, k=top_k)
        sparse_hits = self.bm25_retriever.get_scored_documents(query, top_k)

        dense_scores: Dict[str, float] = {}
        sparse_scores: Dict[str, float] = {}
        doc_lookup: Dict[str, Document] = {}

        for doc, distance in dense_hits:
            doc_id = self._doc_id(doc)
            doc_lookup[doc_id] = doc
            dense_scores[doc_id] = self._distance_to_similarity(float(distance))

        for doc, score in sparse_hits:
            doc_id = self._doc_id(doc)
            doc_lookup[doc_id] = doc
            sparse_scores[doc_id] = score

        dense_norm = self._normalize_scores(dense_scores)
        sparse_norm = self._normalize_scores(sparse_scores)

        combined: List[Tuple[float, Document]] = []
        for doc_id, doc in doc_lookup.items():
            combined_score = self.alpha * dense_norm.get(doc_id, 0.0) + (1 - self.alpha) * sparse_norm.get(doc_id, 0.0)
            combined.append((combined_score, doc))

        combined.sort(key=lambda item: item[0], reverse=True)
        ranked_documents = [doc for score, doc in combined if score > 0]

        if not ranked_documents:
            LOGGER.debug("Hybrid fusion returned no positive scores; falling back to dense results.")
            ranked_documents = [doc for doc, _ in dense_hits] or [doc for doc, _ in sparse_hits]

        return ranked_documents[:top_k]

    def _doc_id(self, doc: Document) -> str:
        source = doc.metadata.get("source", "")
        chunk_id = doc.metadata.get("chunk_id")
        if chunk_id is None:
            chunk_id = abs(hash(doc.page_content))
        return f"{source}::{chunk_id}"

    @staticmethod
    def _distance_to_similarity(distance: float) -> float:
        return 1.0 / (1.0 + max(distance, 0.0))

    @staticmethod
    def _normalize_scores(scores: Dict[str, float]) -> Dict[str, float]:
        if not scores:
            return {}
        values = list(scores.values())
        min_val = min(values)
        max_val = max(values)
        if max_val - min_val < 1e-9:
            return {key: 1.0 for key in scores}
        return {key: (value - min_val) / (max_val - min_val) for key, value in scores.items()}
