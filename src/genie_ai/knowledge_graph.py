from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import networkx as nx
from langchain.schema import Document
from spacy.language import Language

from .nlp_utils import sentence_tokenize

LOGGER = logging.getLogger(__name__)

_ALLOWED_ENTITY_LABELS = {
    "PERSON",
    "ORG",
    "GPE",
    "NORP",
    "FAC",
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "LAW",
    "LOC",
}


@dataclass
class KnowledgeGraphResult:
    graph: nx.Graph
    summary: dict


class KnowledgeGraphBuilder:
    """Build a lightweight knowledge graph via spaCy entity co-occurrence."""

    def __init__(
        self,
        nlp: Language,
        min_entity_char_length: int = 3,
        min_sentence_char_length: int = 20,
    ) -> None:
        self.nlp = nlp
        self.min_entity_char_length = min_entity_char_length
        self.min_sentence_char_length = min_sentence_char_length

    def build(self, documents: Sequence[Document]) -> KnowledgeGraphResult:
        sentence_records = self._prepare_sentences(documents)
        graph = nx.Graph()

        LOGGER.info("Processing %d sentences for knowledge graph construction", len(sentence_records))

        texts = [text for text, _ in sentence_records]
        metadata_records = [meta for _, meta in sentence_records]

        for parsed_sentence, metadata in zip(self.nlp.pipe(texts, batch_size=32), metadata_records):
            entities = self._extract_entities(parsed_sentence)
            if not entities:
                continue
            self._add_entities(graph, entities, metadata)
            self._add_edges(graph, entities, metadata, parsed_sentence.text)

        summary = self._summarize_graph(graph)
        LOGGER.info(
            "Knowledge graph constructed with %d nodes and %d edges",
            graph.number_of_nodes(),
            graph.number_of_edges(),
        )
        return KnowledgeGraphResult(graph=graph, summary=summary)

    def _prepare_sentences(self, documents: Sequence[Document]) -> List[Tuple[str, dict]]:
        sentences: List[Tuple[str, dict]] = []
        for document in documents:
            for sentence in sentence_tokenize(document.page_content):
                sentence = sentence.strip()
                if len(sentence) < self.min_sentence_char_length:
                    continue
                sentences.append((sentence, document.metadata))
        return sentences

    def _extract_entities(self, parsed_sentence) -> List[Tuple[str, str]]:
        entities: List[Tuple[str, str]] = []
        seen = set()
        for ent in parsed_sentence.ents:
            text = ent.text.strip()
            if not text or len(text) < self.min_entity_char_length:
                continue
            if ent.label_ not in _ALLOWED_ENTITY_LABELS:
                continue
            normalized = text.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            entities.append((text, ent.label_))
        return entities

    def _add_entities(self, graph: nx.Graph, entities: Iterable[Tuple[str, str]], metadata: dict) -> None:
        corpus_name = metadata.get("corpus", "unknown")
        source = metadata.get("source", "")
        for text, label in entities:
            if graph.has_node(text):
                node_data = graph.nodes[text]
                node_data["occurrences"] = node_data.get("occurrences", 0) + 1
                node_data.setdefault("entity_types", set()).add(label)
                node_data.setdefault("corpora", set()).add(corpus_name)
                if source:
                    seen_sources = node_data.setdefault("_sources", set())
                    if source not in seen_sources:
                        seen_sources.add(source)
                        node_data["sources_count"] = node_data.get("sources_count", 0) + 1
            else:
                graph.add_node(
                    text,
                    entity_types={label},
                    occurrences=1,
                    corpora={corpus_name},
                    sources_count=1 if source else 0,
                    _sources={source} if source else set(),
                )

    def _add_edges(
        self,
        graph: nx.Graph,
        entities: Sequence[Tuple[str, str]],
        metadata: dict,
        sentence_text: str,
    ) -> None:
        if len(entities) < 2:
            return

        for (source_text, _), (target_text, _) in combinations(entities, 2):
            if graph.has_edge(source_text, target_text):
                edge_data = graph[source_text][target_text]
                edge_data["weight"] = edge_data.get("weight", 0) + 1
            else:
                graph.add_edge(
                    source_text,
                    target_text,
                    relation="co_occurs_with",
                    weight=1,
                    sample_sentence=sentence_text,
                    corpus=metadata.get("corpus", "unknown"),
                )

    def _summarize_graph(self, graph: nx.Graph) -> dict:
        top_entities = sorted(
            (
                {
                    "entity": node,
                    "occurrences": data.get("occurrences", 0),
                    "entity_types": sorted(data.get("entity_types", [])),
                }
                for node, data in graph.nodes(data=True)
            ),
            key=lambda item: item["occurrences"],
            reverse=True,
        )[:10]

        return {
            "nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "top_entities": top_entities,
        }


def persist_knowledge_graph(result: KnowledgeGraphResult, output_dir: Path | str) -> Path:
    """Persist graph and summary to disk, returning the base output directory."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    _sanitize_graph_attributes(result.graph)

    graph_path = output_path / "knowledge_graph.graphml"
    nx.write_graphml(result.graph, graph_path)

    summary_path = output_path / "summary.json"
    summary_path.write_text(json.dumps(result.summary, indent=2), encoding="utf-8")

    LOGGER.info("Persisted knowledge graph to %s", graph_path)
    return output_path


def _sanitize_graph_attributes(graph: nx.Graph) -> None:
    """Convert set attributes to GraphML-friendly strings."""

    for _, data in graph.nodes(data=True):
        entity_types = data.get("entity_types", [])
        corpora = data.get("corpora", [])
        sources = data.get("_sources", [])

        data["entity_types"] = "|".join(sorted(entity_types)) if entity_types else ""
        data["corpora"] = "|".join(sorted(corpora)) if corpora else ""
        data["sources_count"] = int(data.get("sources_count", 0))
        data.pop("_sources", None)

    for _, _, edge_data in graph.edges(data=True):
        edge_data["relation"] = edge_data.get("relation", "co_occurs_with")
        edge_data["weight"] = int(edge_data.get("weight", 1))
