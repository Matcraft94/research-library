"""MCP server for Research Library.

Exposes search and RAG chat tools via the Model Context Protocol
so that Claude Desktop, Cursor, OpenCode, and other MCP clients
can query the personal research library.

Usage::

    # Start the MCP server (stdio transport, for Claude Desktop)
    python -m src.mcp.server

    # Or programmatically
    from src.mcp.server import create_server
    server = create_server()
    server.run()
"""


def __getattr__(name: str):
    """Lazy imports to avoid circular dependency with the mcp SDK package."""
    if name in ("create_server", "main"):
        from src.mcp.server import create_server, main

        globals()[name] = locals()[name]
        if name == "create_server":
            globals()["main"] = main
        else:
            globals()["create_server"] = create_server
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["create_server", "main"]
