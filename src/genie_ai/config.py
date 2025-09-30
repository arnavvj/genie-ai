from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml


@dataclass
class CorpusConfig:
    """Configuration for a document corpus."""

    name: str
    description: str
    source_dir: Path
    file_types: List[str]
    metadata: Dict[str, Any]

    def validate(self) -> "CorpusConfig":
        if not self.source_dir.exists():
            raise FileNotFoundError(f"Corpus directory not found: {self.source_dir}")
        if not self.file_types:
            raise ValueError(f"Corpus {self.name} must define at least one file type")
        return self


@dataclass
class ProjectConfig:
    """Top-level configuration that can serve multiple corpora."""

    default_corpus: str
    corpora: Dict[str, CorpusConfig]

    def get_corpus(self, name: str | None = None) -> CorpusConfig:
        target = name or self.default_corpus
        try:
            return self.corpora[target]
        except KeyError as exc:  # pragma: no cover - defensive programming
            raise KeyError(f"Corpus '{target}' not found in configuration") from exc


def load_project_config(config_path: Path | str = "configs/corpus.yaml") -> ProjectConfig:
    """Load YAML configuration and return a typed representation."""

    path = Path(config_path)
    if not path.exists():  # pragma: no cover - configuration should ship with repository
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    corpora: Dict[str, CorpusConfig] = {}
    for name, payload in raw.get("corpora", {}).items():
        corpus = CorpusConfig(
            name=name,
            description=payload.get("description", ""),
            source_dir=Path(payload.get("source_dir", "")),
            file_types=list(payload.get("file_types", [])),
            metadata=dict(payload.get("metadata", {})),
        ).validate()
        corpora[name] = corpus

    default_corpus = raw.get("default_corpus")
    if default_corpus not in corpora:
        raise ValueError(
            "Default corpus must be defined in the corpora section; "
            f"received '{default_corpus}'"
        )

    return ProjectConfig(default_corpus=default_corpus, corpora=corpora)
