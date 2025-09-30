from __future__ import annotations

import json
import logging
from pathlib import Path

import typer
from rich.console import Console

from genie_ai.config import load_project_config
from genie_ai.ingestion import CorpusIngestionPipeline
from genie_ai.vectorstore import build_chroma_index, DEFAULT_EMBEDDING_MODEL

app = typer.Typer(add_completion=False)
console = Console()


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    )


@app.command()
def main(
    corpus: str | None = typer.Option(None, help="Name of the corpus defined in configs/corpus.yaml"),
    config_path: Path = typer.Option(Path("configs/corpus.yaml"), help="Path to the corpus configuration file."),
    persist_dir: Path = typer.Option(Path("data/processed/chroma"), help="Directory to persist the Chroma index."),
    embedding_model: str = typer.Option(DEFAULT_EMBEDDING_MODEL, help="HuggingFace embedding model."),
    collection_name: str = typer.Option("genie-ai-phase1", help="Chroma collection name."),
    chunk_size: int = typer.Option(600, help="Character chunk size."),
    chunk_overlap: int = typer.Option(120, help="Character overlap between chunks."),
    reset: bool = typer.Option(True, help="Reset the persist directory before indexing."),
    log_level: str = typer.Option("INFO", help="Logging level."),
) -> None:
    """Build (or rebuild) the Phase 1 Chroma vector index."""

    _configure_logging(log_level)
    project_config = load_project_config(config_path)
    corpus_config = project_config.get_corpus(corpus)
    console.print(f"[bold green]Building index for corpus:[/bold green] {corpus_config.name}")

    pipeline = CorpusIngestionPipeline(
        corpus=corpus_config,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = pipeline.run()

    _, metadata = build_chroma_index(
        documents=chunks,
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        collection_name=collection_name,
        reset=reset,
    )

    console.print("\n[bold cyan]Index build complete![/bold cyan]")
    console.print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    app()
