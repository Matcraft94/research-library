"""Obsidian vault synchronisation module.

Generates one Markdown note per document with YAML frontmatter, summary,
key concepts as wiki-links, quotes, and collection links.

Usage::

    from src.obsidian.sync import sync_to_obsidian

    stats = sync_to_obsidian(force=False)
    print(f"Synced {stats.synced} notes, skipped {stats.skipped}")
"""

from src.obsidian.sync import sync_to_obsidian, SyncResult

__all__ = ["sync_to_obsidian", "SyncResult"]
