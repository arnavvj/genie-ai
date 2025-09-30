from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

os.environ['CHROMADB_DISABLE_TELEMETRY'] = '1'
os.environ['ANONYMIZED_TELEMETRY'] = '0'

import typer
from rich.console import Console
from rich.table import Table

from genie_ai.config import load_project_config
from genie_ai.ingestion import CorpusIngestionPipeline
from genie_ai.knowledge_graph import KnowledgeGraphBuilder, persist_knowledge_graph
from genie_ai.spacy_utils import SpacyModelNotFoundError, load_spacy_model

app = typer.Typer(add_completion=False)
console = Console()


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    )


@app.command()
def main(
    corpus: Optional[str] = typer.Option(
        None,
        "--corpus",
        help="Corpus name from configs/corpus.yaml",
    ),
    config_path: Path = typer.Option(
        Path("configs/corpus.yaml"),
        "--config-path",
        help="Path to corpus configuration.",
    ),
    spacy_model: str = typer.Option(
        "en_core_web_sm",
        "--spacy-model",
        help="spaCy model to use for entity extraction.",
    ),
    persist_dir: Path = typer.Option(
        Path("data/processed/kg"),
        "--persist-dir",
        help="Directory to persist the knowledge graph.",
    ),
    min_sentence_length: int = typer.Option(
        20,
        "--min-sentence-length",
        help="Minimum sentence length to consider (characters).",
    ),
    min_entity_length: int = typer.Option(
        3,
        "--min-entity-length",
        help="Minimum entity text length (characters).",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging verbosity.",
    ),
) -> None:
    """Build and persist the Phase 2 knowledge graph."""

    _configure_logging(log_level)

    try:
        nlp = load_spacy_model(spacy_model)
    except SpacyModelNotFoundError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1)

    project_config = load_project_config(config_path)
    corpus_config = project_config.get_corpus(corpus)
    console.print(f"[bold green]Building knowledge graph for:[/bold green] {corpus_config.name}")

    ingestion = CorpusIngestionPipeline(corpus=corpus_config)
    documents = ingestion.load_documents()

    builder = KnowledgeGraphBuilder(
        nlp=nlp,
        min_sentence_char_length=min_sentence_length,
        min_entity_char_length=min_entity_length,
    )
    result = builder.build(documents)

    persist_knowledge_graph(result, persist_dir)

    console.print("\n[bold cyan]Knowledge graph build complete![/bold cyan]")
    console.print(json.dumps(result.summary, indent=2))

    if result.summary["top_entities"]:
        table = Table(title="Top Entities", show_lines=False)
        table.add_column("Rank", justify="right")
        table.add_column("Entity")
        table.add_column("Types")
        table.add_column("Occurrences", justify="right")

        for idx, item in enumerate(result.summary["top_entities"], start=1):
            table.add_row(
                str(idx),
                item["entity"],
                ", ".join(item["entity_types"]) or "-",
                str(item["occurrences"]),
            )
        console.print(table)


if __name__ == "__main__":
    app()
