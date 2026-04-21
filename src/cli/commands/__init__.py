"""CLI commands for the Research Library.

Each module provides a command or group of commands.
Use ``register_command(app)`` to attach to the main Typer app.

Example::

    from src.cli.commands import status, web
    
    status.register_command(app)
    web.register_command(app)
"""

from src.cli.commands import status, web

__all__ = ["status", "web"]
