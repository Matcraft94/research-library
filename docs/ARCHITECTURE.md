# Research Library — Architecture Document

## 1. Design Principles

1. **Local-first**: All data (index, embeddings, cache) stays on your machine.
2. **In-situ indexing**: Documents are never copied. Only metadata, chunks, and embeddings are stored.
3. **Privacy-by-default**: Local embeddings and local LLM (Ollama) are the defaults.
4. **Modularity**: Each phase can be developed and tested independently.
5. **Obsidian-native**: The Obsidian sync produces plain Markdown with YAML frontmatter.

---

## 2. System Context

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER INTERFACES                                │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────────────────────┐  │
│  │  CLI     │  │ Streamlit│  │ Obsidian │  │  Claude Desktop (MCP)      │  │
│  │ (Typer)  │  │  (Web)   │  │  (Vault) │  │  (search + chat tools)     │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └─────────────┬──────────────┘  │
└───────┼─────────────┼─────────────┼──────────────────────┼─────────────────┘
        │             │             │                      │
        └─────────────┴─────────────┴──────────────────────┘
                              │
                    ┌─────────▼──────────┐
                    │   CORE SERVICES    │
                    │  ┌──────────────┐  │
                    │  │ Config       │  │
                    │  │ Models       │  │
                    │  │ Database     │  │
                    │  └──────────────┘  │
                    └─────────┬──────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
┌───────▼────────┐  ┌─────────▼──────────┐  ┌──────▼───────┐
│  INGESTION     │  │  SEARCH & RAG      │  │  GRAPH       │
│  ┌──────────┐  │  │  ┌────────────┐    │  │  ┌────────┐  │
│  │ Crawler  │  │  │  │ Indexer    │    │  │  │Concept │  │
│  │ Extractor│  │  │  │ Hybrid FTS │    │  │  │Extractor│  │
│  │ Chunker  │  │  │  │ RAG Engine │    │  │  │ Graph  │  │
│  │ Enricher │  │  │  └────────────┘    │  │  │ Builder│  │
│  └──────────┘  │  └────────────────────┘  │  └────────┘  │
└────────────────┘                            └──────────────┘
```

---

## 3. Component Details

### 3.1 Core (`src/core/`)

#### `config.py`
Loads `config.toml` into a typed Pydantic `Settings` object. Validates paths exist.

#### `models.py`
Pydantic v2 models for all domain entities:
- `Document`
- `Chunk`
- `Quote`
- `Collection`
- `ReadingStatus`
- `SearchResult`
- `ChatMessage`
- `ConceptNode`
- `ConceptEdge`

#### `database.py`
SQLite connection manager with schema initialization. Key tables:

```sql
-- Documents table
CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    file_path TEXT UNIQUE NOT NULL,
    file_hash TEXT UNIQUE NOT NULL,
    file_size INTEGER,
    mime_type TEXT,
    title TEXT,
    authors TEXT,          -- JSON array
    year INTEGER,
    summary TEXT,
    tags TEXT,             -- JSON array
    topics TEXT,           -- JSON array
    difficulty TEXT,
    language TEXT,
    page_count INTEGER,
    extraction_quality REAL,
    indexed_at TEXT,
    updated_at TEXT
);

-- Chunks table
CREATE TABLE chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    content TEXT NOT NULL,
    chunk_index INTEGER,
    page_start INTEGER,
    page_end INTEGER,
    section_title TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

-- Quotes table
CREATE TABLE quotes (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    content TEXT NOT NULL,
    page INTEGER,
    quote_type TEXT,
    note TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

-- Collections table
CREATE TABLE collections (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    description TEXT,
    document_ids TEXT,     -- JSON array
    created_at TEXT,
    updated_at TEXT
);

-- Reading status table
CREATE TABLE reading_status (
    document_id TEXT PRIMARY KEY,
    status TEXT,
    progress_percent REAL,
    last_page INTEGER,
    updated_at TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

-- FTS5 virtual table for documents + chunks
CREATE VIRTUAL TABLE content_fts USING fts5(
    title, content,
    content='',
    content_rowid='rowid'
);
```

#### `sqlite-vec` virtual table
```sql
CREATE VIRTUAL TABLE vec_chunks USING vec0(
    embedding float[384]
);
```

---

### 3.2 Ingestion Pipeline (`src/ingestion/`)

#### `crawler.py`
```python
def scan_library(config: Config) -> list[Document]:
    """Recursively scan configured paths and yield Document stubs."""
```

Rules:
- Follow `scan_paths` from `config.toml`
- Skip `exclude_patterns`
- Only process `supported_extensions`
- Compute SHA-256 hash
- Detect duplicates by hash (warn, don't re-index unless forced)

#### `extractors/pdf_extractor.py`
Primary: `pymupdf`
Fallback: `marker` (if installed) for academic PDFs with heavy math/layout.

Returns:
- `full_text: str`
- `pages: list[str]`
- `metadata: dict` (title, author, etc. from PDF meta if available)

#### `chunker.py`
Semantic chunking strategy:
1. Split by page boundaries first.
2. Within a page, split by paragraph (`\n\n`).
3. Merge short paragraphs (< 100 chars) with neighbors.
4. Cap chunk size at ~1000 tokens (configurable).
5. Preserve `page_start`, `page_end`, and `section_title` (heuristic from font sizes).

#### `enricher.py`
Uses LLM to enrich a `Document` from its extracted text.

Prompt template (simplified):
```
Given the first 5000 words of a document, extract:
- Title
- Authors (list)
- Year (if present)
- Summary (3-5 sentences)
- Tags (5-10 keywords)
- Topics (3-5 broad subjects)
- Difficulty level (introductory, intermediate, advanced)
- Language
```

---

### 3.3 Search & RAG (`src/search/`)

#### `indexer.py`
```python
def index_chunks(chunks: list[Chunk]) -> None:
    """Generate embeddings and insert into sqlite-vec."""
```

Batch embedding with `sentence-transformers`. Also populates `content_fts` with chunk text.

#### `hybrid_search.py`
```python
def search(query: str, mode: str = "hybrid", top_k: int = 10) -> list[SearchResult]:
    """
    mode = "fts" | "vector" | "hybrid" | "document"
    """
```

- **FTS**: BM25 ranking on `content_fts`
- **Vector**: cosine similarity on `vec_chunks`
- **Hybrid**: RRF fusion of FTS and vector results
- **Document mode**: Aggregate chunk scores by document, return top documents

#### `rag_engine.py`
```python
def chat(query: str, history: list[ChatMessage]) -> ChatMessage:
    """
    1. Retrieve top-k chunks via hybrid search.
    2. Format context with citations: [Source: filename, Page: N]
    3. Call LLM with system prompt: "Answer ONLY from the provided context."
    4. Return response + cited sources.
    """
```

---

### 3.4 Graph (`src/graph/`)

#### `concept_extractor.py`
Two strategies:
1. **LLM-based**: Ask LLM to list top 10 concepts from a document.
2. **Embedding-based**: Cluster chunk embeddings and label clusters with TF-IDF.

#### `concept_graph.py`
```python
def build_graph(documents: list[Document], concepts: list[Concept]) -> Graph:
    """
    Nodes: concepts and documents
    Edges: concept appears in document (weighted by frequency/prominence)
    """
```

Exports:
- `to_mermaid()`: Markdown-compatible diagram
- `to_d3_json()`: For web visualization
- `to_dot()`: For GraphViz rendering

---

### 3.5 Obsidian Sync (`src/obsidian/`)

#### `sync.py`
```python
def sync_to_obsidian(documents: list[Document]) -> None:
    """Generate or update Markdown notes in the configured Obsidian vault."""
```

Each note:
```markdown
---
id: doc-uuid
title: "Real Analysis"
authors: ["Walter Rudin"]
year: 1976
tags: [math, analysis, real-numbers, topology]
topics: [Mathematics]
difficulty: advanced
file_path: /home/lucy/Respaldos_Disco/Completo_Documentos/Biblioteca/...
status: unread
---

# Real Analysis

## Summary
Classic text on real analysis covering measure theory, integration, and functional analysis.

## Key Concepts
- [[Measure Theory]]
- [[Lebesgue Integration]]
- [[Metric Spaces]]

## Quotes
- "A measure is a function that assigns a size to sets..." (p. 12) [Quote ID: q-uuid]

## Collections
- [[Collection/Graduate Math]]
```

---

### 3.6 CLI (`src/cli/`)

#### `main.py` (Typer)
```bash
rl scan [--force]                    # Re-scan library paths
rl search "query" [--mode hybrid]    # Search library
rl chat                              # Interactive chat mode
rl sync-obsidian                     # Sync to Obsidian vault
rl collections list                  # List collections
rl collections create "name"         # Create collection
rl collections add "name" --doc-id   # Add document to collection
rl status                            # Show indexing stats
```

---

### 3.7 Web UI (`src/web/`)

#### `app.py` (Streamlit)
Pages:
1. **Dashboard**: Stats (total docs, indexed, collections, reading progress)
2. **Search**: Text input, mode selector, results with snippets
3. **Chat**: Conversational interface with message history
4. **Graph**: Concept graph visualization (using `st.graphviz_chart` or D3 via `components.html`)
5. **Collections**: Manage virtual shelves

---

### 3.8 MCP Server (`src/mcp/`)

#### `server.py`
Exposes two tools:

1. **`rl_search`**
   - Input: `query: str`, `mode: str = "hybrid"`, `top_k: int = 5`
   - Output: list of results with document title, snippet, page

2. **`rl_chat`**
   - Input: `query: str`
   - Output: LLM response with cited sources

---

## 4. Data Flow: Indexing a New Document

```
User runs: rl scan
    │
    ▼
Crawler detects new PDF
    │
    ▼
Extractor parses text (pymupdf → fallback marker)
    │
    ▼
Chunker splits into semantic chunks
    │
    ▼
Enricher calls LLM for metadata
    │
    ▼
Indexer generates embeddings + populates FTS5
    │
    ▼
Document is now searchable via CLI, Web, MCP, and Obsidian
```

---

## 5. Error Handling & Resilience

| Scenario | Strategy |
|----------|----------|
| PDF extraction fails | Log error, mark document `status = failed`, skip indexing |
| LLM enrichment fails | Fall back to filename as title, empty metadata |
| sqlite-vec unavailable | Graceful fallback to FTS-only search |
| Ollama not running | CLI warns user; cloud LLM can be configured as fallback |
| Duplicate file detected | Skip by default; `--force` to re-index |
| Very large PDF (>500 MB) | Process in streaming mode; cap max chunks per doc |

---

## 6. Performance Targets

- **Crawl + extract** 3,600 documents: < 2 hours (parallelized where possible)
- **Embed** all chunks: < 1 hour on CPU with `all-MiniLM-L6-v2`
- **Search query latency**: < 500ms
- **Chat RAG latency**: < 5s with local LLM, < 2s with cloud LLM
