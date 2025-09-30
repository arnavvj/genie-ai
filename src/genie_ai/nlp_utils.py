from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Iterable, List

import nltk

LOGGER = logging.getLogger(__name__)


def ensure_nltk_resource(resource: str) -> bool:
    """Ensure that an NLTK resource is available locally."""

    try:
        nltk.data.find(resource)
        return True
    except LookupError:
        target = resource.split("/")[-1]
        try:
            nltk.download(target, quiet=True)
            nltk.data.find(resource)
            LOGGER.info("Downloaded NLTK resource '%s'", resource)
            return True
        except LookupError:
            LOGGER.warning(
                "NLTK resource '%s' is unavailable. Falling back to heuristic tokenization.",
                resource,
            )
            return False


@lru_cache(maxsize=1)
def _stopwords() -> set[str]:
    if ensure_nltk_resource("corpora/stopwords"):
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    # Basic fallback stopword list
    return {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "in",
        "on",
        "for",
        "with",
        "to",
        "of",
    }


def sentence_tokenize(text: str) -> List[str]:
    if ensure_nltk_resource("tokenizers/punkt"):
        from nltk.tokenize import sent_tokenize

        return sent_tokenize(text)

    # Fallback: split on punctuation.
    return [chunk.strip() for chunk in re.split(r"(?<=[.!?])\s+", text) if chunk.strip()]


def word_tokenize(text: str) -> List[str]:
    if ensure_nltk_resource("tokenizers/punkt"):
        from nltk.tokenize import word_tokenize as nltk_word_tokenize

        return nltk_word_tokenize(text)

    return re.findall(r"\b\w+\b", text.lower())


def keyword_score(query: str, candidate: str, min_token_length: int = 3) -> float:
    """Compute a simple keyword overlap score between two strings."""

    query_tokens = _filter_tokens(word_tokenize(query), min_token_length)
    candidate_tokens = _filter_tokens(word_tokenize(candidate), min_token_length)
    if not query_tokens:
        return 0.0
    shared = query_tokens.intersection(candidate_tokens)
    return len(shared) / len(query_tokens)


def _filter_tokens(tokens: Iterable[str], min_len: int) -> set[str]:
    stopwords = _stopwords()
    return {tok.lower() for tok in tokens if len(tok) >= min_len and tok.lower() not in stopwords}
