from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

from langchain.schema import Document
from langchain.schema.retriever import BaseRetriever

from .nlp_utils import keyword_score, sentence_tokenize

LOGGER = logging.getLogger(__name__)


@dataclass
class QAResult:
    query: str
    answer: str
    supporting_documents: List[Document]


class ExtractiveQAPipeline:
    """Lightweight QA pipeline that surfaces the most relevant sentence."""

    def __init__(self, retriever: BaseRetriever, candidate_sentence_limit: int = 8) -> None:
        self.retriever = retriever
        self.candidate_sentence_limit = candidate_sentence_limit

    def run(self, query: str, k: int = 4) -> QAResult:
        documents = self.retriever.get_relevant_documents(query, k=k)
        LOGGER.info("Retrieved %d documents for query '%s'", len(documents), query)

        best_sentence = self._select_best_sentence(query, documents)
        return QAResult(query=query, answer=best_sentence, supporting_documents=documents)

    def _select_best_sentence(self, query: str, documents: List[Document]) -> str:
        candidates: List[tuple[float, str]] = []
        for doc in documents:
            for sentence in sentence_tokenize(doc.page_content)[: self.candidate_sentence_limit]:
                score = keyword_score(query, sentence)
                candidates.append((score, sentence.strip()))

        if not candidates:
            LOGGER.warning("Could not extract answer sentence; returning first document snippet.")
            return documents[0].page_content if documents else ""

        candidates.sort(key=lambda item: item[0], reverse=True)
        top_score, top_sentence = candidates[0]
        LOGGER.debug("Top sentence score %.3f", top_score)
        return top_sentence
