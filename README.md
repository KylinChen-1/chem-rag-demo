# Domain-Specific Knowledge Graph RAG Engine (`chem-rag-demo`)

<p align="left">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

An end-to-end **multimodal GraphRAG and knowledge-graph construction pipeline** tailored for **chemical catalysis and materials science** literature (prototyped on methane dry reforming research). Built on top of **LightRAG** (`RAG-Anything`) and **MinerU** multimodal PDF parsing, the engine unifies text, chemical equations, tables, and figure captions into a cleaned **Neo4j** knowledge graph for hybrid vector + graph-traversal retrieval.

---

## Key Engineering Features

1. **Multimodal Scientific PDF ETL (`src/etl`)**
   - Uses **MinerU** for layout-aware multimodal parsing of scientific PDFs (body text, chemical equations, tables, and figure captions).
   - Applies domain-specific post-processing to fix OCR-induced Markdown errors, normalize chemical formulas and tables, and separate main text from Supporting Information.
   - Implements **zero-overlap domain chunking** along paragraph/sentence boundaries to control retrieval granularity without truncating chemical formulas.

2. **Five-Stage Knowledge Graph Cleaning Pipeline (`src/pipeline`, `scripts/run_pipeline.py`)**
   - **Stage 01 — Semantic Entity Alignment:** Merges synonymous catalysis entities (e.g., *"Ni-based catalyst"* / *"Nickel catalyst"*) via embedding similarity + LLM adjudication into a single `canonical_id`.
   - **Stage 02 — Ontology Type Normalization:** Maps extracted entities onto a structured catalysis ontology (`Catalyst`, `Support`, `Chemical`, `Condition`, `Phenomenon`, `Metric`).
   - **Stage 03 — Bilingual Terminology Normalization:** Generates standardized bilingual names for cross-lingual lookup.
   - **Stage 04 — Scientific Relation Extraction:** Upgrades raw co-occurrence links into explicit scientific relations (causal, conditional, characterization).
   - **Stage 05 — Neo4j Ingestion & Indexing:** Loads cleaned GraphML outputs into **Neo4j** with indexes for multi-hop graph traversal.
   - Orchestrated by `scripts/run_pipeline.py` with checkpoint resume and selective stage execution.

3. **Hybrid Retrieval & Web QA (`src/retrieval`, `src/web_ui`)**
   - Combines **LightRAG** dual-storage hybrid retrieval (`mix` / `local` / `global` / `hybrid` modes) with graph centrality (degree, betweenness) and scientific-narrative-stage weighting (`Problem` / `Hypothesis` / `Experiment` / `Result`).
   - Serves an interactive **FastAPI** web interface (`src/web_ui`) for querying and inspecting retrieved graph context.

---

## System Architecture

```text
Raw Scientific PDFs
        │
        ▼  [src/etl: MinerU Multimodal Parsing + Formula/Table Normalization + 0-Overlap Chunking]
Structured Chunks & Initial Entity-Relation Graph
        │
        ▼  [src/pipeline: 5-Stage KG Cleaning (Alignment -> Ontology -> Naming -> Relations -> Neo4j)]
Cleaned Neo4j Knowledge Graph + LightRAG Dual Storage
        │
        ▼  [src/retrieval + src/web_ui: Hybrid Vector/Graph Retrieval + FastAPI QA Interface]
Grounded Multi-Hop Literature QA
```

---

## Tech Stack

- **Language:** Python 3.10+
- **Document Parsing:** MinerU (layout, formulas, tables, captions)
- **RAG & Graph:** LightRAG (`RAG-Anything`), Neo4j, GraphML
- **API & UI:** FastAPI, Uvicorn, OpenAI-compatible LLM endpoints

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set environment variables
export OPENAI_API_KEY="your-api-key"
export NEO4J_URI="bolt://localhost:7687"
export NEO4J_PASSWORD="your-password"

# 3. Run the 5-stage KG cleaning pipeline on the sample GraphML
python scripts/run_pipeline.py --input data/sample_graphml/sample.graphml --force

# 4. Launch the FastAPI QA interface (requires built LightRAG storage)
cd src/web_ui && uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## Note on Data & Scope

`data/` contains only minimal synthetic/sample inputs to illustrate pipeline architecture and reproducibility. No unpublished experimental corpora or proprietary datasets are included. Built on top of [`raganything`](https://github.com/raganything/raganything) and [`LightRAG`](https://github.com/HKUDS/LightRAG).
