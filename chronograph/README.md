# ChronoGraph: Temporal GraphRAG for Enterprise Forensics

**ChronoGraph** is an end-to-end Temporal GraphRAG MVP designed for enterprise digital forensics. Unlike standard vector RAG—which ignores chronological ordering, state validity intervals, and multi-hop causal chains—ChronoGraph extracts timestamped entities, events, and validity windows (`valid_from`, `valid_to`) into a **Temporal Knowledge Graph** paired with a **ChromaDB** vector store.

---

## Key Features

- **Temporal Knowledge Graph Extraction** (`src/temporal_extractor.py`): Structured JSON extraction via `google-genai` (`gemini-2.5-flash`) with relative-to-ISO-8601 UTC timestamp normalization and automatic local-mock fallback.
- **Dual-Backend Graph Store** (`src/graph_store.py`): Zero-config **NetworkX** `MultiDiGraph` with persistent JSON & GraphML serialization (`data/graph/`), plus an optional **Neo4j** adapter (`GRAPH_BACKEND=neo4j`).
- **Vector Store with Temporal Metadata Filters** (`src/vector_store.py`): Persistent **ChromaDB** (`data/chroma/`) supporting Gemini `text-embedding-004` embeddings or deterministic local embeddings offline.
- **Hybrid Temporal Retriever & Synthesizer** (`src/retriever.py`, `src/synthesizer.py`): Query decomposition (point-in-time, ordering, multi-hop causal, state duration), Reciprocal Rank Fusion (RRF), and mandatory `[Source_ID, Timestamp]` inline citations via `gemini-2.5-pro` (or deterministic grounded fallback).
- **High-Contrast Light-Mode Forensic UI** (`app.py`): Interactive Streamlit web app with PyVis graph visualization, Plotly state-validity Gantt timelines, side-by-side ChronoGraph vs. Baseline Vector RAG comparison, and live artifact ingestion.
- **Automated Evaluation Suite** (`eval/run_eval.py`): Benchmarks Baseline Vector RAG vs. ChronoGraph over 20 ground-truth forensic Q&A pairs across **Temporal Precision**, **Multi-Hop Causal Recall**, and **Citation Faithfulness**.

---

## Project Structure

```text
chronograph/
├── .env.example
├── requirements.txt
├── README.md
├── app.py                      # Main Streamlit Forensic Investigation UI
├── src/
│   ├── __init__.py
│   ├── config.py               # Env variables, model configs, light-mode UI theme constants
│   ├── schemas.py              # Pydantic models for Temporal Triplets, Events, Evidence, Query Plans
│   ├── data_generator.py       # Synthetic enterprise breach dataset generator
│   ├── temporal_extractor.py   # LLM structured extraction + relative-to-ISO-8601 normalizer
│   ├── graph_store.py          # Temporal Graph manager (NetworkX default + optional Neo4j adapter)
│   ├── vector_store.py         # ChromaDB ingestion & semantic search with metadata filters
│   ├── retriever.py            # Query decomposer + Hybrid Temporal Graph & Vector Retriever
│   └── synthesizer.py          # Forensic answer generator with mandatory [Source_ID, Timestamp] citations
├── eval/
│   ├── benchmark_dataset.json  # 20 ground-truth forensic Q&A pairs (Point-in-Time, Ordering, Multi-Hop)
│   └── run_eval.py             # Evaluates Baseline Vector RAG vs. ChronoGraph and outputs metrics + charts
└── tests/
    └── test_temporal_logic.py  # Unit tests for timestamp normalization, interval overlap, and graph traversal
```

---

## Quickstart

### 1. Install Dependencies
```bash
cd chronograph
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment (Optional)
```bash
cp .env.example .env
```
- Set `GEMINI_API_KEY` to enable live `gemini-2.5-flash`, `gemini-2.5-pro`, and `text-embedding-004` calls.
- Leave `GEMINI_API_KEY` empty to run immediately in **local-mock mode** with zero API costs.
- Set `GRAPH_BACKEND=neo4j` and Neo4j credentials to mirror writes to a Neo4j instance.

### 3. Run Unit Tests
```bash
pytest -v
```

### 4. Run the Evaluation Benchmark
```bash
python eval/run_eval.py
```
Outputs metrics JSON, per-question CSV, and `eval/results/benchmark_comparison.png`.

### 5. Launch the Streamlit Forensic UI
```bash
streamlit run app.py
```

### 6. Use the Forensic CLI (`cli.py`)
```bash
python cli.py stats
python cli.py verify
python cli.py ask "Who had Temp_Admin_Role on prod-db-01 on 2025-10-08T21:00:00Z?"
python cli.py compare "Who had Temp_Admin_Role on prod-db-01 on 2025-10-08T21:00:00Z?"
python cli.py path bastion-02 185.220.101.42
python cli.py timeline alice.chen
python cli.py ingest path/to/evidence.jsonl
```
