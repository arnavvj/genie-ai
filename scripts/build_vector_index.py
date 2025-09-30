from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Iterable, Optional

os.environ['CHROMADB_DISABLE_TELEMETRY'] = '1'
os.environ['ANONYMIZED_TELEMETRY'] = '0'

import typer
from langchain.schema import Document
from rich.console import Console

from genie_ai.config import load_project_config
from genie_ai.ingestion import CorpusIngestionPipeline
from genie_ai.vectorstore import DEFAULT_EMBEDDING_MODEL, build_chroma_index

app = typer.Typer(add_completion=False)
console = Console()
LOGGER = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    )


def _persist_chunks(chunks: Iterable[Document], persist_dir: Path) -> Path:
    chunk_path = persist_dir / "chunks.jsonl"
    with chunk_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            payload = {
                "page_content": chunk.page_content,
                "metadata": chunk.metadata,
            }
            handle.write(json.dumps(payload) + "\n")
    LOGGER.info("Persisted chunk cache to %s", chunk_path)
    return chunk_path


@app.command()
def main(
    corpus: Optional[str] = typer.Option(
        None,
        "--corpus",
        help="Name of the corpus defined in configs/corpus.yaml",
    ),
    config_path: Path = typer.Option(
        Path("configs/corpus.yaml"),
        "--config-path",
        help="Path to the corpus configuration file.",
    ),
    persist_dir: Path = typer.Option(
        Path("data/processed/chroma"),
        "--persist-dir",
        help="Directory to persist the Chroma index.",
    ),
    embedding_model: str = typer.Option(
        DEFAULT_EMBEDDING_MODEL,
        "--embedding-model",
        help="HuggingFace embedding model.",
    ),
    collection_name: str = typer.Option(
        "genie-ai-phase1",
        "--collection-name",
        help="Chroma collection name.",
    ),
    chunk_size: int = typer.Option(
        600,
        "--chunk-size",
        help="Character chunk size.",
    ),
    chunk_overlap: int = typer.Option(
        120,
        "--chunk-overlap",
        help="Character overlap between chunks.",
    ),
    reset: bool = typer.Option(
        True,
        "--reset",
        help="Reset the persist directory before indexing.",
        show_default=True,
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level.",
    ),
) -> None:
    """Build (or rebuild) the vector index and chunk cache."""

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

    chunk_cache_path = _persist_chunks(chunks, Path(persist_dir))

    metadata.update(
        {
            "num_chunks": len(chunks),
            "chunk_cache": str(chunk_cache_path.resolve()),
        }
    )

    console.print("\n[bold cyan]Index build complete![/bold cyan]")
    console.print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    app()
