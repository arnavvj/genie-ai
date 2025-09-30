from __future__ import annotations

import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from genie_ai.qa import ExtractiveQAPipeline
from genie_ai.vectorstore import DEFAULT_EMBEDDING_MODEL, load_chroma_index

app = typer.Typer(add_completion=False)
console = Console()


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    )


@app.command()
def main(
    query: str = typer.Argument(..., help="Natural language question to run against the index."),
    persist_dir: Path = typer.Option(Path("data/processed/chroma"), help="Chroma persistence directory."),
    embedding_model: str = typer.Option(DEFAULT_EMBEDDING_MODEL, help="Embedding model to recreate the retriever."),
    collection_name: str = typer.Option("genie-ai-phase1", help="Chroma collection name."),
    k: int = typer.Option(4, help="Number of documents to retrieve."),
    log_level: str = typer.Option("INFO", help="Logging level."),
) -> None:
    """Query the Phase 1 vector index with a lightweight extractive QA chain."""

    _configure_logging(log_level)
    vector_store = load_chroma_index(
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        collection_name=collection_name,
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    pipeline = ExtractiveQAPipeline(retriever=retriever)
    result = pipeline.run(query=query, k=k)

    console.print(f"[bold green]Query:[/bold green] {result.query}")
    console.print(f"[bold cyan]Answer:[/bold cyan] {result.answer}\n")

    table = Table(title="Supporting Documents", show_lines=False)
    table.add_column("Rank", justify="right")
    table.add_column("Source", overflow="fold")
    table.add_column("Preview", overflow="fold")

    for idx, doc in enumerate(result.supporting_documents, start=1):
        preview = doc.page_content[:200].replace("\n", " ") + ("..." if len(doc.page_content) > 200 else "")
        table.add_row(str(idx), doc.metadata.get("source", ""), preview)

    console.print(table)


if __name__ == "__main__":
    app()
