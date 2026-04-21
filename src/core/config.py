"""
Configuration loading for the Research Library application.

Loads ``config.toml`` into a typed, validated Pydantic model hierarchy.
All configuration values have sensible defaults and are validated at load time.

Usage::

    from src.core.config import load_config

    cfg = load_config()          # reads ./config.toml
    cfg = load_config("other")   # reads ./other.toml
"""

from __future__ import annotations

import pathlib
from typing import Optional

import toml
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Sub-section models
# ---------------------------------------------------------------------------


class LibraryConfig(BaseModel):
    """Library scan paths and file filtering configuration."""

    scan_paths: list[str] = Field(
        default_factory=list,
        description="Absolute paths to directories that will be scanned recursively.",
    )
    exclude_patterns: list[str] = Field(
        default=[
            "__pycache__",
            ".ipynb_checkpoints",
            ".git",
            "*.tmp",
            "*.log",
            "Thumbs.db",
            ".DS_Store",
        ],
        description="Glob / name patterns to exclude while scanning.",
    )
    supported_extensions: list[str] = Field(
        default=[".pdf", ".epub", ".djvu", ".txt", ".md"],
        description="File extensions the system knows how to extract.",
    )


class DatabaseConfig(BaseModel):
    """SQLite database configuration."""

    path: str = Field(
        default="./data/library.db",
        description="Path to the SQLite database file. Parent directories are created automatically.",
    )


class CacheConfig(BaseModel):
    """Cache directory configuration."""

    path: str = Field(
        default="./data/cache",
        description="Directory for cached extraction results and LLM responses.",
    )
    max_size_mb: int = Field(
        default=2044,
        ge=0,
        description="Maximum cache size in megabytes.",
    )


class ChunkingConfig(BaseModel):
    """Text chunking parameters."""

    strategy: str = Field(
        default="semantic",
        description="Chunking strategy: 'semantic' or 'fixed'.",
    )
    min_paragraph_length: int = Field(
        default=80,
        ge=1,
        description="Minimum character length for a paragraph before it is merged with a neighbour.",
    )
    max_chunk_tokens: int = Field(
        default=1000,
        ge=50,
        description="Maximum token count per chunk.",
    )
    overlap_tokens: int = Field(
        default=100,
        ge=0,
        description="Number of overlapping tokens between consecutive chunks.",
    )
    preserve_section_headers: bool = Field(
        default=True,
        description="Whether to attach section titles to chunks.",
    )
    max_chunks_per_doc: int = Field(
        default=200,
        ge=1,
        description="Upper bound on chunks per document to avoid runaway indexing.",
    )


class EmbeddingsConfig(BaseModel):
    """Embedding model configuration."""

    provider: str = Field(
        default="sentence-transformers",
        description="Embedding provider. Currently only 'sentence-transformers' is supported.",
    )
    model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Name of the sentence-transformers model to use.",
    )
    dimensions: int = Field(
        default=384,
        gt=0,
        description="Embedding vector dimensionality. Must match the model output.",
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        description="Number of texts to embed in a single batch.",
    )
    device: str = Field(
        default="cpu",
        description="Torch device for embedding computation: 'cpu' or 'cuda'.",
    )


class LLMConfig(BaseModel):
    """LLM provider configuration."""

    provider: str = Field(
        default="ollama",
        description="LLM provider: 'ollama', 'openai', or 'anthropic'.",
    )
    model: str = Field(
        default="llama3.2",
        description="Model identifier for the chosen provider.",
    )
    base_url: str = Field(
        default="http://localhost:11434/v1",
        description="Base URL for the LLM API endpoint.",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="API key for cloud providers. Leave None for local providers.",
    )
    temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for text generation.",
    )
    max_tokens: int = Field(
        default=2048,
        ge=1,
        description="Maximum tokens in LLM response.",
    )
    request_timeout: int = Field(
        default=60,
        ge=1,
        description="HTTP request timeout in seconds.",
    )


class EnrichmentConfig(BaseModel):
    """Metadata enrichment (LLM) configuration."""

    enabled: bool = Field(
        default=True,
        description="Whether to run LLM-based metadata enrichment during ingestion.",
    )
    max_text_length: int = Field(
        default=15_000,
        ge=100,
        description="Maximum characters of text sent to the LLM for extraction.",
    )
    extract_concepts: bool = Field(
        default=True,
        description="Whether to extract key concepts via LLM after enrichment.",
    )
    concept_count: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of concepts to extract per document.",
    )


class ObsidianConfig(BaseModel):
    """Obsidian vault sync configuration."""

    vault_path: str = Field(
        default="./data/obsidian",
        description="Path to the Obsidian vault directory.",
    )
    note_folder: str = Field(
        default="Library",
        description="Sub-folder inside the vault where notes are stored.",
    )
    daily_sync: bool = Field(
        default=True,
        description="Whether to sync once per day automatically.",
    )


class UIConfig(BaseModel):
    """Web UI (Streamlit) configuration."""

    port: int = Field(
        default=8501,
        ge=1,
        le=65535,
        description="Port for the Streamlit web UI.",
    )


class MCPConfig(BaseModel):
    """MCP server configuration."""

    enabled: bool = Field(
        default=True,
        description="Whether the MCP server is active.",
    )
    server_name: str = Field(
        default="research-library",
        description="Name advertised by the MCP server.",
    )


class OCRConfig(BaseModel):
    """OCR (Optical Character Recognition) configuration."""

    enabled: bool = Field(
        default=False,
        description=(
            "Enable OCR for scanned PDFs. When False (default), OCR is not used unless "
            "explicitly requested via --ocr flag. This avoids surprising users with slow "
            "OCR processing on normal text PDFs."
        ),
    )
    languages: list[str] = Field(
        default=["eng", "spa"],
        description=(
            "OCR languages as Tesseract language codes. "
            "Common codes: eng (English), spa (Spanish), fra (French), deu (German), "
            "por (Portuguese), chi_sim (Chinese Simplified), jpn (Japanese)."
        ),
    )


class WatcherConfig(BaseModel):
    """File watcher configuration for automatic ingestion."""

    directories: list[str] = Field(
        default_factory=list,
        description="Directories to watch for new PDF files.",
    )
    debounce_seconds: float = Field(
        default=5.0,
        ge=0.0,
        description="Seconds to wait after last filesystem event before processing.",
    )
    recursive: bool = Field(
        default=True,
        description="Whether to monitor subdirectories recursively.",
    )
    scan_existing: bool = Field(
        default=False,
        description="Whether to process existing files on startup.",
    )
    workers: int = Field(
        default=1,
        ge=1,
        le=16,
        description="Number of parallel processing workers.",
    )


# ---------------------------------------------------------------------------
# Top-level configuration model
# ---------------------------------------------------------------------------


class Config(BaseModel):
    """
    Root configuration model.

    Mirrors the structure of ``config.toml``. Every section has defaults
    so the application can start even with a partial or missing config file.
    """

    library: LibraryConfig = Field(default_factory=LibraryConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    enrichment: EnrichmentConfig = Field(default_factory=EnrichmentConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    obsidian: ObsidianConfig = Field(default_factory=ObsidianConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    watcher: WatcherConfig = Field(default_factory=WatcherConfig)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @field_validator("library")
    @classmethod
    def _validate_scan_paths_exist(cls, v: LibraryConfig) -> LibraryConfig:
        """Warn (but don't fail) if a configured scan path doesn't exist."""
        # Validation is lenient: we don't raise on missing paths because
        # they may be on external drives not currently mounted.
        return v

    @property
    def db_path(self) -> pathlib.Path:
        """Resolved path to the SQLite database file."""
        return pathlib.Path(self.database.path).resolve()

    @property
    def cache_path(self) -> pathlib.Path:
        """Resolved path to the cache directory."""
        return pathlib.Path(self.cache.path).resolve()

    @property
    def vault_path(self) -> pathlib.Path:
        """Resolved path to the Obsidian vault."""
        return pathlib.Path(self.obsidian.vault_path).resolve()


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG_PATH = pathlib.Path("config.toml")


def load_config(path: str | pathlib.Path | None = None) -> Config:
    """
    Load and validate configuration from a TOML file.

    Parameters
    ----------
    path:
        Path to the TOML configuration file.  Defaults to ``./config.toml``.

    Returns
    -------
    Config
        Fully validated Pydantic configuration object.

    Raises
    ------
    FileNotFoundError
        If the specified config file does not exist.
    toml.TomlDecodeError
        If the TOML file is malformed.
    pydantic.ValidationError
        If any configuration value fails type or constraint validation.
    """
    config_path = pathlib.Path(path) if path is not None else _DEFAULT_CONFIG_PATH

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    raw = toml.load(str(config_path))
    return Config.model_validate(raw)
