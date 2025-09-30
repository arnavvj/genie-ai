# Genie Knowledge Companion

This repository hosts an end-to-end GenAI engineering project that incrementally builds a production-grade knowledge assistant. Phase 2 expands the system with spaCy-powered entity extraction, a lightweight knowledge graph, and hybrid dense + sparse retrieval.

## Phase 1 deliverables
- Config-driven corpus loader with sample documents in `data/raw`
- NLTK-backed preprocessing and LangChain chunking pipeline
- Chroma vector store built with HuggingFace sentence embeddings
- Lightweight extractive QA CLI returning supporting context
- Companion notebook to explore ingestion steps interactively

## Phase 2 additions
- spaCy integration with reusable model loader (`load_spacy_model`) and entity filters
- Knowledge graph builder producing GraphML + JSON summaries in `data/processed/kg`
- Hybrid retrieval stack combining Chroma similarity search and BM25 scoring
- Chunk cache (`chunks.jsonl`) persisted alongside vector indexes for reproducible retrieval
- CLI to construct the knowledge graph and enhanced query script with retriever selection

## Repository layout
- `configs/` - YAML configuration for corpora and future pipelines
- `data/raw/` - source documents (replace with your own corpus for experiments)
- `data/processed/` - persisted vector indices, chunk caches, and knowledge graphs
- `notebooks/` - walkthrough notebooks (Phase 1 ingestion, Phase 2 exploration)
- `scripts/` - CLI entrypoints for building indexes, graphs, and running queries
- `src/genie_ai/` - core package code (ingestion, QA, knowledge graph, retrievers)

## Getting started
1. Create the Conda environment: `conda env create -f environment.yml`
2. Activate it: `conda activate genie-ai`
3. Install the project in editable mode: `pip install -e .`
4. Download required NLP data once:
   - `python -m nltk.downloader punkt stopwords`
   - `python -m spacy download en_core_web_sm`

### spaCy installation troubleshooting
If your environment lacks network access, download the wheel manually from spaCy's release page
(e.g. `en_core_web_sm-3.7.1-py3-none-any.whl`), copy it into the repository, and install it with:

```
pip install en_core_web_sm-3.7.1-py3-none-any.whl
```

After installation succeeds, verify the model is available via:

```
python -c "import spacy; spacy.load('en_core_web_sm'); print('spaCy model ready')"
```

You do not need to run `spacy link` with modern spaCy releases.

## Usage
- Build or refresh the vector index + chunk cache:
  `python scripts/build_vector_index.py`
- Construct the knowledge graph (GraphML + summary JSON):
  `python scripts/build_knowledge_graph.py`
- Ask a question with configurable retrieval:
  `python scripts/query_vector_index.py "How does the case study use knowledge graphs?" --retriever hybrid`
  - Supported retrievers: `vector` (dense only), `bm25` (sparse only), `hybrid` (score fusion)

The default corpus configuration lives in `configs/corpus.yaml`. Drop additional `.md`/`.txt` files into `data/raw` and rerun the build scripts to refresh indexes and graphs. To refresh dependencies later, run `conda env update -f environment.yml`.

## Roadmap
- **Phase 3**: LlamaIndex integration and evaluation workflows (RAGAS, custom metrics)
- **Phase 4**: HuggingFace optimization strategies, rerankers, and latency profiling
- **Phase 5**: Agentic orchestration (LangGraph), front-end, and reporting assets


