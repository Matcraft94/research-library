# 📚 Research Library v1.0.0

A personal, local-first knowledge engine that indexes your library of PDFs, EPUBs, DJVUs, and documents **in-place**, enabling semantic search, concept discovery, citation networks, and conversational exploration — all running locally with optional NPU acceleration.

## ✨ Features

### 🔍 Intelligent Search
- **Hybrid search** combining FTS5 full-text + vector similarity (sentence-transformers) + Reciprocal Rank Fusion
- **Cross-encoder re-ranking** using `ms-marco-MiniLM-L-6-v2` for improved result precision
- **Document search** — find papers by title, author, or content
- **Chunk-level search** — pinpoint exact passages with page numbers
- **Search by reading status** — filter by unread/reading/read
- **MMR Diversification** — Maximal Marginal Relevance for better result variety

### 💬 Conversational RAG (v1.0.0)
- **Chat with your library** — ask questions grounded in your documents
- **Cross-encoder re-ranking** — improves retrieval precision by 15-25%
- **Query intent classification** — automatically detects factual, comparative, summarization, and list queries
- **Intent-aware responses** — adapts prompt and format based on query type
- **Streaming responses** — real-time token streaming for better UX
- **Cited answers** — every response includes source document and page number
- **Context-aware** — maintains conversation history within sessions

### 🕸️ Concept Graph & Citation Networks
- **Automatic concept extraction** — LLM extracts key concepts from each document
- **Co-occurrence edges** — discovers relationships between concepts
- **Citation network analysis** — extract and visualize citation graphs from papers
- **Interactive visualization** — D3.js and Mermaid graph exports
- **Subgraph exploration** — explore neighborhoods around specific concepts
- **Semantic deduplication** — merges concept variants automatically

### 📄 Local Document Analysis
- **Multi-format support** — PDF, EPUB, DJVU, TXT, MD
- **OCR fallback** — extracts text from scanned PDFs using Tesseract
- **In-place indexing** — documents stay in their original folders
- **Automatic metadata extraction** — title, authors, year, tags, summary
- **Semantic chunking** — divides documents into meaningful fragments
- **Concept extraction** — identifies key concepts with definitions
- **Reading tracker** — track status (unread/reading/read), progress, ratings
- **Virtual collections** — organize documents into custom shelves independent of folders
- **Batch scanning** — recursively scan directories with parallel workers

### 🌐 Web UI (Streamlit)
- **Responsive dashboard** — mobile-friendly interface
- **Document browser** — filter, sort, and manage your library
- **Search interface** — with mode selection (hybrid/FTS/vector/document)
- **Chat interface** — conversational exploration with streaming responses
- **Concept graph** — interactive visualization with D3.js and Mermaid
- **Collection manager** — create and manage virtual shelves

### 🔌 Integrations
- **Obsidian sync** — export library as linked Markdown notes with wiki-links
- **MCP server** — query your library from Claude Desktop via stdio
- **Zotero export** — export documents to Zotero format
- **FLM/NPU support** — native FastFlowLM integration for NPU-accelerated inference

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- [FastFlowLM (FLM)](https://github.com/FastFlowLM/FastFlowLM) for NPU inference (optional — Ollama or OpenAI also supported)

### Installation

```bash
# Clone and install
git clone https://github.com/yourusername/research-library.git
cd research-library
pip install -e .

# Or install with dev dependencies
pip install -e ".[dev]"

# For E2E testing (optional)
pip install playwright && playwright install chromium
```

### Configuration

Edit `config.toml`:

```toml
[library]
scan_paths = [
    "/path/to/your/papers",
    "/path/to/your/books",
]

[llm]
# Option 1: FLM with NPU (recommended for local inference)
provider = "flm"
model = "qwen3.5:9b"
base_url = "http://localhost:52625/v1"

# Option 2: Ollama
# provider = "ollama"
# model = "llama3.2"
# base_url = "http://localhost:11434/v1"

# Option 3: OpenAI
# provider = "openai"
# model = "gpt-4o-mini"
# api_key = "sk-..."

[llm.extra]
pmode = "performance"  # powersaver | balanced | performance | turbo
```

### Usage

```bash
# 1. Scan your library
rl scan /path/to/documents --recursive --workers 4

# 2. Check status
rl status

# 3. Search
rl search "machine learning"
rl search "quantum field theory" --mode vector

# 4. Chat
rl chat "What papers discuss renormalization?"

# 5. Build concept graph
rl graph build

# 6. Explore graph
rl graph show "Renormalization Group"
rl graph export --format mermaid

# 7. Summarize document
rl summarize <document-id>

# 8. Manage collections
rl collection create "Quantum Papers"
rl collection add "Quantum Papers" <doc-id>

# 9. Sync to Obsidian
rl sync-obsidian

# 10. Launch web UI
rl web
```

---

## 🏗️ Architecture

```
research-library/
├── data/
│   ├── library.db          # SQLite + sqlite-vec + FTS5
│   ├── cache/              # Cached extractions
│   └── obsidian/           # Auto-generated Obsidian vault
├── src/
│   ├── core/               # Config, Pydantic models, database, LLM providers
│   │   └── llm/            # LLM provider registry (Ollama, FLM, OpenAI-compatible)
│   ├── ingestion/          # Extractors (PDF, EPUB, DJVU, OCR), chunker, enricher
│   ├── search/             # Indexer, hybrid search (FTS5 + vector + RRF), cross-encoder re-ranking
│   ├── graph/              # Concept extraction, concept graph, citation networks
│   ├── citations/          # Citation extraction and graph analysis
│   ├── summarization/      # Automatic paper summarization
│   ├── export/             # Zotero and other export formats
│   ├── obsidian/           # Vault sync with wiki-links
│   ├── cli/                # Typer CLI with rich output
│   │   ├── commands/       # Modular command implementations
│   │   ├── main.py         # CLI entry point (registers all commands)
│   │   └── utils.py        # Shared CLI helpers (DB, LLM, progress bars)
│   ├── web/                # Streamlit UI (responsive, mobile-friendly)
│   │   ├── app.py          # Entry point and page router
│   │   ├── utils.py        # Shared helpers (cached resources, responsive CSS)
│   │   └── page_modules/   # Modular page implementations
│   └── mcp/                # MCP server for Claude Desktop integration
├── tests/                  # 199+ tests (unit, integration, E2E)
├── docs/                   # Architecture, specs, roadmap
├── config.toml             # User configuration
└── README.md               # This file
```

### RAG Pipeline Architecture

```mermaid
graph TD
    A[User Query] --> B{Intent Classification}
    B -->|factual| C[Hybrid Search<br/>FTS5 + Vector + RRF]
    B -->|comparative| C
    B -->|summarization| C
    B -->|list| C
    
    C --> D[Cross-Encoder<br/>Re-ranking]
    D --> E[Build Context<br/>Deduplicate + Truncate]
    E --> F{Has History?}
    F -->|Yes| G[Intent-Aware Prompt<br/>+ Conversation History]
    F -->|No| H[Intent-Aware Prompt]
    G --> I[LLM Generate]
    H --> I
    I --> K{Streaming?}
    K -->|Yes| L[Stream Tokens<br/>Real-time]
    K -->|No| M[Return Complete<br/>Answer]
    L --> J["Return Answer<br/>with Citations N"]
    M --> J
    
    style A fill:#e1f5fe
    style J fill:#c8e6c9
    style D fill:#fff3e0
    style K fill:#fff3e0
```

### System Architecture

```mermaid
graph LR
    subgraph CLI
        A1[scan.py] 
        A2[search.py]
        A3[chat.py]
        A4[graph.py]
    end
    
    subgraph Web["Web UI Streamlit"]
        B1[dashboard]
        B2[search]
        B3[chat]
        B4[documents]
    end
    
    subgraph Core
        C1[Database<br/>SQLite + FTS5 + vec]
        C2[LLM Registry]
        C3[Prompts]
    end
    
    subgraph Search
        D1[Hybrid Search]
        D2[Cross-Encoder<br/>Re-ranking]
        D3[RAG Pipeline<br/>+ Intent Classifier]
    end
    
    A1 --> C1
    A2 --> D1
    B3 --> D3
    D1 --> D2
    D2 --> D3
    D3 --> C2
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.11+ |
| Database | SQLite + `sqlite-vec` (vector) + FTS5 (full-text) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Re-ranking | `cross-encoder` (`ms-marco-MiniLM-L-6-v2`) |
| LLM Providers | FLM (NPU), Ollama, OpenAI, Kimi, GLM, Claude |
| PDF Extraction | `pymupdf` (+ OCR fallback) |
| EPUB Extraction | `ebooklib` |
| Web UI | Streamlit (responsive, mobile-friendly) |
| CLI | Typer + Rich |
| Graph | NetworkX + D3.js + Mermaid |
| Testing | pytest + Playwright (E2E, optional) |

---

## 📊 Database Schema

The SQLite database includes:

- **`documents`** — metadata (title, authors, year, tags, summary, etc.)
- **`chunks`** — semantically chunked text with page numbers
- **`quotes`** — extracted quotes with context
- **`collections`** — virtual shelves with document lists
- **`reading_status`** — tracking progress, status, ratings
- **`concepts`** — extracted key concepts with definitions
- **`concept_document_map`** — many-to-many concept↔document
- **`concept_edges`** — weighted co-occurrence relationships
- **`content_fts`** — FTS5 virtual table for full-text search
- **`vec_chunks`** — sqlite-vec virtual table for vector search

---

## 🧠 RAG Pipeline

The RAG (Retrieval-Augmented Generation) pipeline has been significantly enhanced in v1.0.0:

### Key Improvements

1. **Cross-Encoder Re-ranking**: After initial retrieval with hybrid search, a cross-encoder re-ranks results for better precision
2. **Query Intent Classification**: Automatically classifies queries as factual, comparative, summarization, or list
3. **Intent-Aware Prompts**: Adapts system prompts based on detected intent for better responses
4. **Streaming Support**: Real-time token streaming for improved user experience
5. **Conversation Memory**: Maintains last 5 turns with automatic trimming

### Usage

```python
from src.search.rag_pipeline import RAGPipeline
from src.core.database import Database

db = Database("./data/library.db")
pipeline = RAGPipeline(db)

# Standard chat
response = await pipeline.chat("What is machine learning?")
print(response.answer)

# Streaming chat
async for chunk in pipeline.chat_stream("Explain neural networks"):
    print(chunk, end="")
```

---

## 📸 Screenshots

### Dashboard
![Dashboard](docs/screenshots/dashboard.png)
*Overview of library statistics and recent documents*

### Search Interface
![Search](docs/screenshots/search.png)
*Hybrid search with filters and result highlighting*

### Chat Interface
![Chat](docs/screenshots/chat.png)
*Conversational RAG with source citations and streaming*

### Documents Browser
![Documents](docs/screenshots/documents.png)
*Browse and manage your document library*

### Concept Graph
![Concept Graph](docs/screenshots/concept_graph.png)
*Interactive Mermaid visualization of concept relationships*

---

## 🧪 Testing

```bash
# Run unit tests (fast)
pytest tests/core/ tests/search/ tests/graph/ tests/ingestion/ -q

# Run integration tests (require embeddings model)
pytest tests/ -m integration

# Run E2E frontend tests (optional — requires Playwright)
pytest tests/web/test_e2e_frontend.py

# Run specific module
pytest tests/core/test_llm.py -v

# Run all tests except optional E2E (takes ~5 minutes)
pytest tests/ --ignore=tests/web/test_e2e_frontend.py --ignore=tests/test_mcp.py
```

---

## 🎯 CLI Commands

```bash
rl scan <path>              # Scan documents (PDF, EPUB, DJVU)
rl search <query>           # Hybrid search
rl chat <question>          # Conversational RAG
rl graph build              # Extract concepts and build graph
rl graph show <concept>     # Show concept neighborhood
rl graph export             # Export graph (mermaid/dot/json)
rl summarize <doc-id>       # Summarize document
rl collection <cmd>         # Manage collections
rl status                   # Show library statistics
rl sync-obsidian            # Sync to Obsidian vault
rl web                      # Launch Streamlit UI
rl watch <dirs>             # Watch directories for new PDFs
```

---

## 🔌 LLM Provider Configuration

### FLM (NPU-Accelerated) — Recommended
```toml
[llm]
provider = "flm"
model = "qwen3.5:9b"
base_url = "http://localhost:52625/v1"

[llm.extra]
pmode = "performance"  # powersaver | balanced | performance | turbo
auto_start = true
```

### Ollama
```toml
[llm]
provider = "ollama"
model = "llama3.2"
base_url = "http://localhost:11434/v1"
```

### OpenAI / Claude / Kimi / GLM
```toml
[llm]
provider = "openai"  # or "claude", "kimi", "glm"
model = "gpt-4o-mini"
api_key = "sk-..."
```

---

## 📈 Performance

With FLM on NPU:
- **Scanning**: ~1-2 seconds per PDF page
- **Search**: <100ms for hybrid search across 1,000+ chunks
- **Re-ranking**: ~50-200ms per query (cross-encoder)
- **Concept extraction**: ~5-10 seconds per document (qwen3.5:9b)
- **Chat RAG**: ~2-5 seconds per response (with streaming)

---

## 🆕 What's New in v1.0.0

### Major Features
- **Cross-Encoder Re-ranking** — Improved retrieval precision with `ms-marco-MiniLM-L-6-v2`
- **Query Intent Classification** — Automatically detects query type (factual, comparative, summarization, list)
- **Intent-Aware Prompts** — Adapts response format based on query intent
- **Streaming Responses** — Real-time token streaming in chat interface
- **Modular CLI** — Extracted 12 commands into dedicated modules
- **Modular Web UI** — Split monolithic app.py into page modules
- **Responsive Design** — Mobile-friendly CSS with adaptive layouts

### Improvements
- **Code Quality** — Replaced bare `except Exception` with specific exception types
- **Testing** — 199+ tests including Playwright E2E tests
- **Dependencies** — Added ebooklib, beautifulsoup4, playwright, pytest-asyncio
- **Documentation** — Comprehensive README with architecture diagrams

---

## 📝 License

[Hippocratic License 3.0](https://firstdonoharm.dev/) - An ethical open source license that prohibits use for human rights violations, environmental destruction, and other harmful activities. See [LICENSE](LICENSE) for full terms.

---

## 🤝 Contributing

This project was built with a combination of swarm coordination and focused development. See `docs/PROJECT_PLAN.md` and `docs/ROADMAP.md` for the full development history.

To contribute:
1. Run tests: `pytest tests/`
2. Check types: `mypy src/`
3. Format code: `ruff format src/`
4. Submit PR with clear description

---

## 🙏 Acknowledgments

- **Sentence Transformers** for efficient embeddings
- **Cross-Encoders** for improved retrieval precision
- **FastFlowLM** for NPU-optimized local inference
- **Ollama** for easy local LLM serving
- **sqlite-vec** for vector search in SQLite
- **Streamlit** for the web UI framework
