"""Web command for the Research Library CLI.

Launches the Streamlit web UI.
"""

from __future__ import annotations

from pathlib import Path

import typer

from src.cli.utils import console, err_console


def register_command(app: typer.Typer) -> None:
    """Register the web command with the CLI app."""
    app.command()(web)


def web(
    port: int = typer.Option(8501, "--port", "-p", help="Port for the Streamlit server."),
    host: str = typer.Option("localhost", "--host", "-h", help="Host to bind the server to."),
) -> None:
    """[bold]Launch[/bold] the Streamlit web UI.

    Opens the Research Library dashboard in your browser.

    Examples::

        rl web
        rl web --port 8080
        rl web --host 0.0.0.0
    """
    import subprocess

    app_path = str(Path(__file__).resolve().parents[3] / "src" / "web" / "app.py")
    cmd = [
        "streamlit",
        "run",
        app_path,
        "--server.port",
        str(port),
        "--server.address",
        host,
    ]

    console.print("[green]Starting Research Library web UI...[/green]")
    console.print(f"[dim]URL: http://{host}:{port}[/dim]")

    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        err_console.print(
            "[red]Error:[/red] Streamlit not found. Install it with: pip install streamlit"
        )
        raise typer.Exit(code=1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Web UI stopped.[/yellow]")
