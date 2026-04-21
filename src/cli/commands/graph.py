"""Graph sub-app for the Research Library CLI.

Explore and export the concept knowledge graph.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

import pydantic
import toml
import typer
from rich.panel import Panel
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
)
from rich.table import Table

from src.cli.utils import console, err_console, get_db


graph_app = typer.Typer(
    name="graph",
    help="Explore and export the concept knowledge graph.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


def register_app(app: typer.Typer) -> None:
    """Register the graph sub-app with the main CLI app."""
    app.add_typer(graph_app, name="graph")


def _ensure_concept_schema(db: "Database") -> None:
    """Ensure concept tables exist in the database."""
    db.connect().executescript("""
        CREATE TABLE IF NOT EXISTS concepts (
            id          TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            definition  TEXT,
            frequency   INTEGER DEFAULT 0,
            created_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS concept_document_map (
            concept_id  TEXT NOT NULL,
            document_id TEXT NOT NULL,
            PRIMARY KEY (concept_id, document_id)
        );
        CREATE TABLE IF NOT EXISTS concept_edges (
            source_id   TEXT NOT NULL,
            target_id   TEXT NOT NULL,
            weight      REAL DEFAULT 1.0,
            edge_type   TEXT DEFAULT 'co_occurrence',
            PRIMARY KEY (source_id, target_id)
        );
        CREATE INDEX IF NOT EXISTS idx_concepts_name ON concepts(name);
        CREATE INDEX IF NOT EXISTS idx_cdm_document ON concept_document_map(document_id);
        CREATE INDEX IF NOT EXISTS idx_cdm_concept ON concept_document_map(concept_id);
        CREATE INDEX IF NOT EXISTS idx_edges_source ON concept_edges(source_id);
        CREATE INDEX IF NOT EXISTS idx_edges_target ON concept_edges(target_id);
    """)


def _get_graph_extractor(db: "Database"):
    """Create a ConceptExtractor if an LLM provider is available.

    Returns None if no LLM provider can be configured.
    """
    try:
        from src.core.config import load_config
        from src.core.llm.base import LLMConfig

        cfg = load_config()
    except (FileNotFoundError, toml.TomlDecodeError, pydantic.ValidationError):
        return None

    llm_cfg = LLMConfig(
        provider=cfg.llm.provider,
        model=cfg.llm.model,
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key,
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        request_timeout=cfg.llm.request_timeout,
    )

    from src.cli.utils import create_llm_provider

    provider = create_llm_provider(llm_cfg)
    if provider is None:
        return None

    from src.graph.concept_extractor import ConceptExtractor

    return ConceptExtractor(db=db, llm_provider=provider)


def _get_neighbors(db: "Database", concept_id: str) -> list[dict]:
    """Get all concepts connected by an edge to the given concept."""
    return db.fetchall(
        """SELECT c.id, c.name, c.definition, c.frequency,
                  MAX(e.weight) as max_weight
           FROM concepts c
           INNER JOIN concept_edges e ON (
               (e.source_id = ? AND e.target_id = c.id)
               OR
               (e.target_id = ? AND e.source_id = c.id)
           )
           WHERE c.id != ?
           GROUP BY c.id
           ORDER BY max_weight DESC""",
        (concept_id, concept_id, concept_id),
    )


def _build_neighborhood(
    db: "Database", concept_id: str, depth: int
) -> dict[str, dict]:
    """BFS to collect concepts within ``depth`` hops.

    Returns dict mapping concept_id -> {name, definition, frequency, depth}.
    """
    visited: dict[str, dict] = {}
    # Seed: the starting concept
    seed = db.fetchone("SELECT id, name, definition, frequency FROM concepts WHERE id = ?", (concept_id,))
    if seed is None:
        return visited
    visited[concept_id] = {
        "name": seed["name"],
        "definition": seed["definition"],
        "frequency": seed["frequency"],
        "depth": 0,
    }

    frontier = [concept_id]
    current_depth = 0

    while frontier and current_depth < depth:
        next_frontier: list[str] = []
        current_depth += 1
        for cid in frontier:
            neighbors = _get_neighbors(db, cid)
            for n in neighbors:
                nid = n["id"]
                if nid not in visited:
                    visited[nid] = {
                        "name": n["name"],
                        "definition": n["definition"],
                        "frequency": n["frequency"],
                        "depth": current_depth,
                    }
                    next_frontier.append(nid)
        frontier = next_frontier

    return visited


def _collect_edges_for(db: "Database", concept_ids: set[str]) -> list[dict]:
    """Collect all edges where both endpoints are in ``concept_ids``."""
    if not concept_ids:
        return []
    placeholders = ",".join("?" for _ in concept_ids)
    ids = list(concept_ids)
    return db.fetchall(
        f"""SELECT e.source_id, e.target_id, e.weight, e.edge_type
            FROM concept_edges e
            WHERE e.source_id IN ({placeholders})
              AND e.target_id IN ({placeholders})""",
        (*ids, *ids),
    )


def _format_mermaid(
    concepts: list[dict], edges: list[dict]
) -> str:
    """Render concepts and edges as a Mermaid flowchart."""
    # Build safe IDs (replace spaces, lowercase)
    def _safe_id(name: str) -> str:
        return name.replace(" ", "_").replace("-", "_").lower()

    id_map = {c["id"]: _safe_id(c["name"]) for c in concepts}
    name_map = {c["id"]: c["name"] for c in concepts}

    lines = ["graph LR"]
    for edge in edges:
        src_id = id_map.get(edge["source_id"])
        tgt_id = id_map.get(edge["target_id"])
        if src_id and tgt_id:
            src_name = name_map[edge["source_id"]]
            tgt_name = name_map[edge["target_id"]]
            lines.append(f'    {src_id}["{src_name}"] --> {tgt_id}["{tgt_name}"]')

    # Add isolated nodes
    connected = set()
    for edge in edges:
        connected.add(edge["source_id"])
        connected.add(edge["target_id"])
    for c in concepts:
        if c["id"] not in connected:
            safe = _safe_id(c["name"])
            lines.append(f'    {safe}["{c["name"]}"]')

    return "\n".join(lines)


def _format_dot(
    concepts: list[dict], edges: list[dict]
) -> str:
    """Render concepts and edges in Graphviz DOT format."""
    def _safe(name: str) -> str:
        return name.replace(" ", "_").replace("-", "_")

    id_map = {c["id"]: _safe(c["name"]) for c in concepts}
    name_map = {c["id"]: c["name"] for c in concepts}

    lines = ["digraph concept_graph {"]
    lines.append("    rankdir=LR;")

    # Nodes
    for c in concepts:
        safe = id_map[c["id"]]
        label = c["name"].replace('"', '\\"')
        lines.append(f'    {safe} [label="{label}"];')

    # Edges
    for edge in edges:
        src = id_map.get(edge["source_id"])
        tgt = id_map.get(edge["target_id"])
        if src and tgt:
            w = edge["weight"]
            lines.append(f'    {src} -> {tgt} [weight={w:.1f}];')

    lines.append("}")
    return "\n".join(lines)


def _format_d3(
    concepts: list[dict], edges: list[dict]
) -> str:
    """Render concepts and edges as D3-compatible JSON."""
    nodes = [
        {"id": c["id"], "name": c["name"], "frequency": c.get("frequency", 0)}
        for c in concepts
    ]
    links = [
        {"source": e["source_id"], "target": e["target_id"], "weight": e["weight"]}
        for e in edges
    ]
    return json.dumps({"nodes": nodes, "links": links}, indent=2)


def _find_path_bfs(
    db: "Database", start_id: str, end_id: str
) -> list[str] | None:
    """BFS shortest path between two concept IDs.

    Returns ordered list of concept IDs, or None if no path exists.
    """
    if start_id == end_id:
        return [start_id]

    visited: set[str] = {start_id}
    queue: list[tuple[str, list[str]]] = [(start_id, [start_id])]

    while queue:
        current, path = queue.pop(0)
        neighbors = _get_neighbors(db, current)

        for n in neighbors:
            nid = n["id"]
            if nid == end_id:
                return path + [nid]
            if nid not in visited:
                visited.add(nid)
                queue.append((nid, path + [nid]))

    return None


@graph_app.command("build")
def graph_build(
    document_id: Optional[str] = typer.Option(
        None, "--document-id", "-d", help="Extract concepts for a specific document."
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Build[/bold] the concept graph by extracting concepts from documents.

    Uses an LLM to extract key concepts from document text and creates
    co-occurrence edges between them.

    Without ``--document-id``, processes all documents in the library
    that have text content.

    Examples::

        rl graph build
        rl graph build --document-id abc-123-def
    """
    db = get_db(db_path)
    _ensure_concept_schema(db)

    # Get document IDs to process
    if document_id:
        doc_rows = db.fetchone(
            "SELECT id FROM documents WHERE id = ?", (document_id,)
        )
        doc_ids = [document_id] if doc_rows else []
    else:
        rows = db.fetchall("SELECT id FROM documents")
        doc_ids = [r["id"] for r in rows]

    if not doc_ids:
        db.close()
        console.print("[yellow]No documents found to process.[/yellow]")
        raise typer.Exit(code=0)

    extractor = _get_graph_extractor(db)
    if extractor is None:
        db.close()
        console.print(
            "[yellow]No LLM provider available.[/yellow] "
            "Configure LLM settings (e.g. Ollama) to extract concepts."
        )
        raise typer.Exit(code=0)

    total_extracted = 0

    for doc_id in doc_ids:
        with Progress(
            SpinnerColumn(),
            TextColumn(f"[bold blue]Extracting concepts from[/bold blue] {doc_id[:12]}..."),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("extract", total=None)

            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    concepts = []
                else:
                    concepts = loop.run_until_complete(
                        extractor.extract_from_document(doc_id)
                    )
            except RuntimeError:
                try:
                    concepts = asyncio.run(extractor.extract_from_document(doc_id))
                except Exception as exc:
                    err_console.print(f"[red]Failed:[/red] {doc_id[:12]}: {exc}")
                    concepts = []
            except Exception as exc:
                err_console.print(f"[red]Failed:[/red] {doc_id[:12]}: {exc}")
                concepts = []

        total_extracted += len(concepts)
        if concepts:
            names = ", ".join(c.name for c in concepts[:5])
            suffix = f" (+{len(concepts) - 5} more)" if len(concepts) > 5 else ""
            console.print(
                f"[green]✓[/green] {doc_id[:12]}: {len(concepts)} concepts — {names}{suffix}"
            )
        else:
            console.print(f"[dim]  {doc_id[:12]}: no new concepts[/dim]")

    db.close()

    console.print()
    console.print(
        Panel(
            f"[bold green]Graph build complete![/bold green]\n\n"
            f"  Documents processed: [cyan]{len(doc_ids)}[/cyan]\n"
            f"  Concepts extracted:  [cyan]{total_extracted}[/cyan]",
            title="Summary",
            border_style="green",
        )
    )


@graph_app.command("show")
def graph_show(
    concept_name: str = typer.Argument(..., help="Name of the concept to explore."),
    depth: int = typer.Option(
        1, "--depth", "-d", help="Neighborhood depth (number of hops)."
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Show[/bold] the local neighborhood of a concept.

    Displays a concept and its connected neighbors up to ``--depth`` hops,
    along with edge weights.

    Examples::

        rl graph show "Neural Networks"
        rl graph show "Attention" --depth 2
    """
    db = get_db(db_path)
    _ensure_concept_schema(db)

    # Look up the concept
    concept = db.fetchone(
        "SELECT id, name, definition, frequency FROM concepts WHERE name = ?",
        (concept_name,),
    )
    if concept is None:
        db.close()
        err_console.print(f"[red]Concept not found:[/red] '{concept_name}'")
        raise typer.Exit(code=1)

    # Build neighborhood
    neighborhood = _build_neighborhood(db, concept["id"], depth)
    concept_ids = set(neighborhood.keys())
    edges = _collect_edges_for(db, concept_ids)

    db.close()

    # Display concept detail
    details = f"  Name:       [bold cyan]{concept['name']}[/bold cyan]\n"
    details += f"  Definition: {concept['definition'] or '—'}\n"
    details += f"  Frequency:  {concept['frequency']}\n"
    details += f"  Neighbors:  {len(neighborhood) - 1} (depth={depth})"
    console.print()
    console.print(Panel(details, title="Concept", border_style="blue"))

    # Build neighbors table
    if len(neighborhood) > 1:
        table = Table(
            title=f"Neighborhood (depth {depth})",
            show_header=True,
            header_style="bold cyan",
            border_style="dim",
        )
        table.add_column("Concept", style="cyan")
        table.add_column("Depth", justify="right", width=6)
        table.add_column("Frequency", justify="right", width=10)
        table.add_column("Definition", max_width=50, no_wrap=False)

        for cid, info in sorted(neighborhood.items(), key=lambda x: (x[1]["depth"], -x[1]["frequency"])):
            if cid == concept["id"]:
                continue
            defn = info["definition"] or "—"
            if len(defn) > 50:
                defn = defn[:47] + "..."
            table.add_row(
                info["name"],
                str(info["depth"]),
                str(info["frequency"]),
                defn,
            )

        console.print()
        console.print(table)

        # Show edges
        if edges:
            edge_lines = []
            name_map = {cid: info["name"] for cid, info in neighborhood.items()}
            for e in edges[:10]:
                src = name_map.get(e["source_id"], e["source_id"][:8])
                tgt = name_map.get(e["target_id"], e["target_id"][:8])
                edge_lines.append(f"  {src} ──({e['weight']:.1f})── {tgt}")
            console.print("\n[bold]Edges:[/bold]")
            console.print("\n".join(edge_lines))
            if len(edges) > 10:
                console.print(f"  [dim]... and {len(edges) - 10} more[/dim]")


@graph_app.command("export")
def graph_export(
    format: str = typer.Option(
        "mermaid", "--format", "-f", help="Export format: mermaid, dot, d3."
    ),
    output: Optional[str] = typer.Option(
        None, "--output", "-o", help="Output file path (stdout if omitted)."
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Export[/bold] the concept graph in Mermaid, DOT, or D3 JSON format.

    Generates a visualization-ready representation of the entire concept
    graph.  Useful for rendering in tools like Mermaid Live, Graphviz,
    or D3.js.

    Examples::

        rl graph export --format mermaid
        rl graph export --format dot --output graph.dot
        rl graph export --format d3 --output graph.json
    """
    valid_formats = {"mermaid", "dot", "d3"}
    if format not in valid_formats:
        err_console.print(
            f"[red]Invalid format:[/red] '{format}'. "
            f"Choose from: {', '.join(sorted(valid_formats))}"
        )
        raise typer.Exit(code=1)

    db = get_db(db_path)
    _ensure_concept_schema(db)

    # Fetch all concepts
    rows = db.fetchall("SELECT id, name, definition, frequency FROM concepts")
    concepts = [
        {"id": r["id"], "name": r["name"], "definition": r["definition"], "frequency": r["frequency"]}
        for r in rows
    ]

    if not concepts:
        db.close()
        console.print("[yellow]No concepts in the graph. Run 'rl graph build' first.[/yellow]")
        raise typer.Exit(code=0)

    # Fetch all edges
    edge_rows = db.fetchall(
        "SELECT source_id, target_id, weight, edge_type FROM concept_edges"
    )
    edges = [
        {"source_id": r["source_id"], "target_id": r["target_id"], "weight": r["weight"], "edge_type": r["edge_type"]}
        for r in edge_rows
    ]

    db.close()

    # Render
    formatters = {
        "mermaid": _format_mermaid,
        "dot": _format_dot,
        "d3": _format_d3,
    }
    rendered = formatters[format](concepts, edges)

    # Output
    if output:
        Path(output).write_text(rendered, encoding="utf-8")
        console.print(f"[green]✓[/green] Exported {len(concepts)} concepts, {len(edges)} edges to [cyan]{output}[/cyan]")
    else:
        # Bypass Rich markup parser — [label="..."] in DOT/Mermaid would be eaten
        sys.stdout.write("\n" + rendered + "\n")


@graph_app.command("central")
def graph_central(
    top_k: int = typer.Option(
        10, "--top-k", "-k", help="Number of top concepts to show."
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Show central concepts[/bold] ranked by connectivity and frequency.

    Centrality is computed as: frequency × (1 + edge_count).

    Displays a Rich table with concept name, frequency, edge count,
    and computed centrality score.

    Examples::

        rl graph central
        rl graph central --top-k 5
    """
    db = get_db(db_path)
    _ensure_concept_schema(db)

    # Compute centrality: frequency * (1 + edge_count)
    rows = db.fetchall(
        """SELECT c.id, c.name, c.definition, c.frequency,
                  (SELECT COUNT(*) FROM concept_edges e
                   WHERE e.source_id = c.id OR e.target_id = c.id) AS edge_count
           FROM concepts c
           ORDER BY (c.frequency * (1 + (
               SELECT COUNT(*) FROM concept_edges e
               WHERE e.source_id = c.id OR e.target_id = c.id
           ))) DESC
           LIMIT ?""",
        (top_k,),
    )

    db.close()

    if not rows:
        console.print("[yellow]No concepts found. Run 'rl graph build' first.[/yellow]")
        raise typer.Exit(code=0)

    # Build table
    table = Table(
        title=f"Central Concepts (top {top_k})",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
        title_style="bold",
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Concept", style="bold cyan")
    table.add_column("Frequency", justify="right", width=10)
    table.add_column("Edges", justify="right", width=7)
    table.add_column("Score", justify="right", style="green", width=8)
    table.add_column("Definition", max_width=45, no_wrap=False)

    for i, row in enumerate(rows, 1):
        freq = row["frequency"]
        edges = row["edge_count"]
        score = freq * (1 + edges)
        defn = row["definition"] or "—"
        if len(defn) > 45:
            defn = defn[:42] + "..."

        table.add_row(
            str(i),
            row["name"],
            str(freq),
            str(edges),
            f"{score:.1f}",
            defn,
        )

    console.print()
    console.print(table)


@graph_app.command("path")
def graph_path(
    from_concept: str = typer.Argument(..., help="Source concept name."),
    to_concept: str = typer.Argument(..., help="Target concept name."),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Find the shortest path[/bold] between two concepts.

    Uses BFS to find the shortest path through the concept graph.
    Displays the path as a chain of concept names with edge weights.

    Examples::

        rl graph path "Neural Networks" "Transformer"
        rl graph path "Attention" "Gradient Descent"
    """
    db = get_db(db_path)
    _ensure_concept_schema(db)

    # Look up both concepts
    src = db.fetchone(
        "SELECT id, name FROM concepts WHERE name = ?", (from_concept,)
    )
    tgt = db.fetchone(
        "SELECT id, name FROM concepts WHERE name = ?", (to_concept,)
    )

    if src is None:
        db.close()
        err_console.print(f"[red]Concept not found:[/red] '{from_concept}'")
        raise typer.Exit(code=1)

    if tgt is None:
        db.close()
        err_console.print(f"[red]Concept not found:[/red] '{to_concept}'")
        raise typer.Exit(code=1)

    # Same concept
    if src["id"] == tgt["id"]:
        db.close()
        console.print(f"[cyan]{from_concept}[/cyan] (trivial path — same concept)")
        raise typer.Exit(code=0)

    # BFS
    path_ids = _find_path_bfs(db, src["id"], tgt["id"])

    if path_ids is None:
        db.close()
        console.print(
            f"[yellow]No path found[/yellow] between "
            f"'[cyan]{from_concept}[/cyan]' and '[cyan]{to_concept}[/cyan]'."
        )
        raise typer.Exit(code=0)

    # Resolve names
    id_to_name: dict[str, str] = {}
    for pid in path_ids:
        row = db.fetchone("SELECT name FROM concepts WHERE id = ?", (pid,))
        if row:
            id_to_name[pid] = row["name"]

    # Get edge weights along the path
    path_labels: list[str] = []
    for i in range(len(path_ids) - 1):
        s_id = path_ids[i]
        t_id = path_ids[i + 1]
        edge = db.fetchone(
            """SELECT weight FROM concept_edges
               WHERE (source_id = ? AND target_id = ?)
                  OR (source_id = ? AND target_id = ?)""",
            (s_id, t_id, t_id, s_id),
        )
        weight = edge["weight"] if edge else 0.0
        src_name = id_to_name.get(s_id, s_id[:8])
        tgt_name = id_to_name.get(t_id, t_id[:8])
        path_labels.append(f"{src_name} ──({weight:.1f})── {tgt_name}")

    db.close()

    # Display
    console.print()
    console.print(
        Panel(
            f"[bold]Path:[/bold] [cyan]{from_concept}[/cyan] → [cyan]{to_concept}[/cyan]\n"
            f"[bold]Hops:[/bold] {len(path_ids) - 1}",
            title="Shortest Path",
            border_style="green",
        )
    )

    for label in path_labels:
        console.print(f"  {label}")

    console.print(
        f"\n[dim]Path length: {len(path_ids) - 1} hop(s)[/dim]"
    )
