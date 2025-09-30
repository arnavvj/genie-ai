# Genie Knowledge Companion

This repository hosts an end-to-end GenAI engineering project that incrementally builds a production-grade knowledge assistant. Phase 1 focuses on establishing the ingestion pipeline, vector index, and baseline extractive QA over an enterprise architecture governance corpus.

## Phase 1 deliverables
- Config-driven corpus loader with sample documents in `data/raw`
- NLTK-backed preprocessing and LangChain chunking pipeline
- Chroma vector store built with HuggingFace sentence embeddings
- Lightweight extractive QA CLI returning supporting context
- Companion notebook to explore ingestion steps interactively

## Repository layout
- `configs/` - YAML configuration for corpora and future pipelines
- `data/raw/` - source documents (replace with your own corpus for experiments)
- `data/processed/` - persisted vector indices and artifacts
- `notebooks/` - walkthrough notebooks (Phase 1 ingestion demo)
- `scripts/` - CLI entrypoints for building indexes and running queries
- `src/genie_ai/` - core package code (ingestion, QA, vector store helpers)

## Getting started
1. Create the Conda environment: `conda env create -f environment.yml`
2. Activate it: `conda activate genie-ai`
3. Install the project in editable mode: `pip install -e .`
4. (Optional) Download NLTK data once: `python -m nltk.downloader punkt stopwords`
5. Build the vector index: `python scripts/build_vector_index.py`
6. Ask a question: `python scripts/query_vector_index.py "How does the case study use knowledge graphs?"`

The default corpus configuration lives in `configs/corpus.yaml`. Drop additional `.md`/`.txt` files into `data/raw` and rerun the build script to refresh the index. To refresh dependencies later, run `conda env update -f environment.yml`.

## Roadmap
- **Phase 2**: spaCy entity extraction, knowledge-graph construction, hybrid BM25 + vector retriever
- **Phase 3**: LlamaIndex integration and evaluation workflows (RAGAS, custom metrics)
- **Phase 4**: HuggingFace optimization strategies, rerankers, and latency profiling
- **Phase 5**: Agentic orchestration (LangGraph), front-end, and reporting assets
