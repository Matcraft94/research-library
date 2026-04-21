# Research Library — Technical Specifications

## 1. Dependencies

### Core
```txt
pydantic>=2.0
toml>=0.10.2
python-dateutil>=2.8.2
```

### Database
```txt
sqlite-vec>=0.1.0
```

### PDF Extraction
```txt
pymupdf>=1.23.0
# Optional fallback
# marker-pdf>=0.2.0
# pdfplumber>=0.10.0
```

### ML / Embeddings
```txt
sentence-transformers>=2.3.0
torch>=2.0.0
numpy>=1.24.0
```

### LLM
```txt
openai>=1.12.0
anthropic>=0.18.0
httpx>=0.27.0
```

### Web & CLI
```txt
streamlit>=1.32.0
typer>=0.9.0
rich>=13.0.0
```

### MCP
```txt
mcp>=1.0.0
```

---

## 2. File Type Support

| Format | Extension | Extraction Method | Priority |
|--------|-----------|-------------------|----------|
| PDF | `.pdf` | `pymupdf` | Primary |
| PDF (math-heavy) | `.pdf` | `marker` | Fallback |
| EPUB | `.epub` | `ebooklib` + `beautifulsoup4` | Primary |
| DJVU | `.djvu` | `djvulibre` CLI wrapper | Primary |
| Plain text | `.txt` | Native Python | Primary |
| Markdown | `.md` | Native Python | Primary |

---

## 3. Chunking Configuration

```toml
[chunking]
strategy = "semantic"
min_paragraph_length = 80
max_chunk_tokens = 1000
overlap_tokens = 100
preserve_section_headers = true
```

---

## 4. Embedding Configuration

```toml
[embeddings]
provider = "sentence-transformers"
model = "all-MiniLM-L6-v2"
dimensions = 384
batch_size = 32
device = "cpu"  # or "cuda" if available
```

### Alternative Models
| Model | Dimensions | Speed | Quality | Best For |
|-------|------------|-------|---------|----------|
| `all-MiniLM-L6-v2` | 384 | Fast | Good | Default, general use |
| `all-mpnet-base-v2` | 768 | Medium | Better | Higher quality needs |
| `nomic-embed-text-v1` | 768 | Medium | Good | Long documents |

---

## 5. LLM Prompts

### 5.1 Metadata Extraction

```markdown
You are a research librarian. Given the first ~5000 words of an academic document, extract the following metadata as JSON:

{
  "title": "string",
  "authors": ["string"],
  "year": integer or null,
  "summary": "3-5 sentences",
  "tags": ["5-10 specific keywords"],
  "topics": ["3-5 broad academic subjects"],
  "difficulty": "introductory" | "intermediate" | "advanced",
  "language": "ISO 639-1 code"
}

Rules:
- If the text is in Spanish, respond in Spanish.
- If year is not found, use null.
- Difficulty should reflect the assumed prerequisite knowledge.
```

### 5.2 Concept Extraction

```markdown
Given the following document summary and key chunks, list the 10 most important concepts or ideas discussed. For each concept, provide a 1-sentence definition.

Respond as JSON:
{
  "concepts": [
    {"name": "string", "definition": "string"}
  ]
}
```

### 5.3 RAG System Prompt

```markdown
You are a research assistant with access to a personal library of documents. Answer the user's question using ONLY the provided context. If the context does not contain enough information, say so.

For every claim you make, cite the source using the format [Source: filename, Page: N].

Context:
---
{context}
---
```

---

## 6. SQLite Schema (Detailed)

### `documents`
```sql
CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    file_path TEXT UNIQUE NOT NULL,
    file_hash TEXT UNIQUE NOT NULL,
    file_size INTEGER DEFAULT 0,
    mime_type TEXT DEFAULT 'application/pdf',
    title TEXT,
    authors TEXT DEFAULT '[]',
    year INTEGER,
    summary TEXT,
    tags TEXT DEFAULT '[]',
    topics TEXT DEFAULT '[]',
    difficulty TEXT CHECK(difficulty IN ('introductory', 'intermediate', 'advanced')),
    language TEXT DEFAULT 'en',
    page_count INTEGER,
    extraction_quality REAL DEFAULT 0.0,
    extraction_error TEXT,
    indexed_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX idx_documents_hash ON documents(file_hash);
CREATE INDEX idx_documents_title ON documents(title);
```

### `chunks`
```sql
CREATE TABLE chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    content TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    section_title TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE INDEX idx_chunks_document ON chunks(document_id);
```

### `quotes`
```sql
CREATE TABLE quotes (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    content TEXT NOT NULL,
    page INTEGER,
    quote_type TEXT DEFAULT 'paragraph' CHECK(quote_type IN ('paragraph', 'figure', 'code', 'theorem', 'definition')),
    note TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE INDEX idx_quotes_document ON quotes(document_id);
```

### `collections`
```sql
CREATE TABLE collections (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    description TEXT,
    document_ids TEXT DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
```

### `reading_status`
```sql
CREATE TABLE reading_status (
    document_id TEXT PRIMARY KEY,
    status TEXT DEFAULT 'unread' CHECK(status IN ('unread', 'reading', 'read')),
    progress_percent REAL,
    last_page INTEGER,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);
```

### FTS5
```sql
CREATE VIRTUAL TABLE content_fts USING fts5(
    content,
    content_rowid='rowid'
);

-- We maintain a separate mapping table to link FTS rowids to chunk IDs
CREATE TABLE fts_chunk_map (
    fts_rowid INTEGER PRIMARY KEY,
    chunk_id TEXT UNIQUE NOT NULL,
    document_id TEXT NOT NULL
);
```

### Vector Table (`sqlite-vec`)
```sql
CREATE VIRTUAL TABLE vec_chunks USING vec0(
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT,
    embedding float[384]
);
```

---

## 7. RRF Fusion Formula

For hybrid search, combine FTS rank and vector distance using Reciprocal Rank Fusion:

```python
def rrf_score(rank_fts: int, rank_vec: int, k: int = 60) -> float:
    return 1.0 / (k + rank_fts) + 1.0 / (k + rank_vec)
```

Final ranking: sort by `rrf_score` descending.

---

## 8. MCP Tool Schemas

### `rl_search`
```json
{
  "name": "rl_search",
  "description": "Search the personal research library for relevant documents and passages.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "Natural language search query"},
      "mode": {"type": "string", "enum": ["fts", "vector", "hybrid", "document"], "default": "hybrid"},
      "top_k": {"type": "integer", "default": 5}
    },
    "required": ["query"]
  }
}
```

### `rl_chat`
```json
{
  "name": "rl_chat",
  "description": "Ask a question to the research library and get a cited answer based on indexed documents.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "Question to ask the library"}
    },
    "required": ["query"]
  }
}
```

---

## 9. Testing Strategy

### Unit Tests
- `test_crawler.py`: path scanning, hash computation, duplicate detection
- `test_chunker.py`: chunk boundaries, overlap, section preservation
- `test_database.py`: CRUD operations, cascade deletes
- `test_hybrid_search.py`: FTS, vector, and RRF ranking correctness

### Integration Tests
- `test_ingestion.py`: full pipeline from PDF to indexed chunks
- `test_rag_engine.py`: RAG with mocked LLM
- `test_obsidian_sync.py`: Markdown generation and vault update

### E2E Tests
- `test_cli.py`: invoke Typer commands and verify database state
- `test_mcp.py`: spin up MCP server and call tools

---

## 10. Security & Privacy

- No document content is sent to cloud APIs unless explicitly configured.
- Default embedding model runs entirely offline.
- Default LLM is local (Ollama).
- File paths in the database are absolute; ensure the database file itself is protected.
- MCP server only exposes search and chat; no write operations exposed to external agents by default.
