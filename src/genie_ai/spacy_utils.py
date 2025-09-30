from __future__ import annotations

from functools import lru_cache

import spacy
from spacy.language import Language


class SpacyModelNotFoundError(RuntimeError):
    """Raised when the requested spaCy model is unavailable locally."""


@lru_cache(maxsize=4)
def load_spacy_model(model_name: str = "en_core_web_sm") -> Language:
    """Return a cached spaCy model, raising an informative error if missing."""

    try:
        return spacy.load(model_name)
    except OSError as exc:  # pragma: no cover - dependent on local environment
        raise SpacyModelNotFoundError(
            f"spaCy model '{model_name}' is not installed. "
            f"Run `python -m spacy download {model_name}` before using the knowledge graph builder."
        ) from exc
