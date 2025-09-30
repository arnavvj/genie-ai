from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import List, Optional

os.environ['CHROMADB_DISABLE_TELEMETRY'] = '1'
os.environ['ANONYMIZED_TELEMETRY'] = '0'

from langchain.schema import Document
from rich.console import Console
from rich.table import Table

from genie_ai.config import load_project_config
from genie_ai.ingestion import CorpusIngestionPipeline
from genie_ai.qa import ExtractiveQAPipeline
from genie_ai.retrievers import BM25Retriever, HybridRetriever
from genie_ai.vectorstore import DEFAULT_EMBEDDING_MODEL, load_chroma_index

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the knowledge corpus with vector, BM25, or hybrid retrieval.",
    )
    parser.add_argument(
        "query",
        help="Natural language question to run against the index.",
    )
    parser.add_argument(
        "--retriever",
        choices=["vector", "bm25", "hybrid"],
        default="vector",
        help="Retrieval mode to use (default: vector).",
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="Corpus name from configs/corpus.yaml (needed if retriever != vector).",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path("configs/corpus.yaml"),
        help="Path to corpus configuration file.",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=Path("data/processed/chroma"),
        help="Chroma persistence directory.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="Embedding model to recreate the retriever.",
    )
    parser.add_argument(
        "--collection-name",
        default="genie-ai-phase1",
        help="Chroma collection name.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.6,
        help="Hybrid fusion weight (dense contribution).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Number of documents to retrieve.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (default: INFO).",
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    )


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    console = Console()

    vector_store = load_chroma_index(
        persist_dir=args.persist_dir,
        embedding_model=args.embedding_model,
        collection_name=args.collection_name,
    )

    chunks: List[Document] = []
    if args.retriever in {"bm25", "hybrid"}:
        chunks = _load_chunks(args.persist_dir)
        if not chunks:
            console.print(
                "[bold yellow]Chunk cache not found; rebuilding from source documents.[/bold yellow]"
            )
            project_config = load_project_config(args.config_path)
            corpus_config = project_config.get_corpus(args.corpus)
            ingestion = CorpusIngestionPipeline(corpus=corpus_config)
            documents = ingestion.load_documents()
            chunks = ingestion.chunk_documents(documents)

    if args.retriever == "vector":
        retriever = vector_store.as_retriever(search_kwargs={"k": args.k})
    elif args.retriever == "bm25":
        retriever = BM25Retriever(documents=chunks, k=args.k)
    else:
        bm25 = BM25Retriever(documents=chunks, k=args.k)
        retriever = HybridRetriever(
            vector_store=vector_store,
            bm25_retriever=bm25,
            alpha=args.alpha,
            k=args.k,
        )

    pipeline = ExtractiveQAPipeline(retriever=retriever)
    result = pipeline.run(query=args.query, k=args.k)

    console.print(f"[bold green]Query:[/bold green] {result.query}")
    console.print(f"[bold cyan]Answer:[/bold cyan] {result.answer}\n")

    table = Table(title="Supporting Documents", show_lines=False)
    table.add_column("Rank", justify="right")
    table.add_column("Source", overflow="fold")
    table.add_column("Preview", overflow="fold")

    for idx, doc in enumerate(result.supporting_documents, start=1):
        preview = doc.page_content[:200].replace("\n", " ") + (
            "..." if len(doc.page_content) > 200 else ""
        )
        table.add_row(str(idx), doc.metadata.get("source", ""), preview)

    console.print(table)


def _load_chunks(persist_dir: Path) -> List[Document]:
    chunk_path = persist_dir / "chunks.jsonl"
    if not chunk_path.exists():
        return []

    documents: List[Document] = []
    with chunk_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            documents.append(Document(page_content=payload["page_content"], metadata=payload["metadata"]))
    return documents


if __name__ == "__main__":
    main()

