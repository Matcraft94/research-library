"""Citations sub-app for the Research Library CLI.

Extract and analyse the citation network across documents.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.panel import Panel
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
)
from rich.table import Table

from src.cli.utils import console, err_console, get_db


citations_app = typer.Typer(
    name="citations",
    help="Extract and analyse the citation network across documents.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


def register_app(app: typer.Typer) -> None:
    """Register the citations sub-app with the main CLI app."""
    app.add_typer(citations_app, name="citations")


def _build_citation_graph(db: "Database") -> "CitationGraph":
    """Build a CitationGraph from all documents in the database.

    Pipeline:
    1. Fetch every document.
    2. Extract citations from each document's text (via chunks).
    3. Fuzzy-match citations to document records.
    4. Build and return a CitationGraph.
    """
    from src.citations.extractor import extract_citations, match_citation_to_document
    from src.citations.graph import CitationGraph
    from src.core.models import Document

    # 1. Fetch all documents
    doc_rows = db.fetchall(
        """SELECT id, file_path, file_hash, file_size, mime_type,
                  title, authors, year, summary, tags, topics,
                  difficulty, language, page_count,
                  extraction_quality, indexed_at, updated_at
           FROM documents"""
    )
    if not doc_rows:
        return CitationGraph()

    documents: list[Document] = []
    for row in doc_rows:
        def _col(key: str, default=None):
            """Safely get a column from an sqlite3.Row."""
            try:
                val = row[key]
                return val if val is not None else default
            except (KeyError, IndexError):
                return default

        authors_raw = _col("authors")
        if isinstance(authors_raw, str):
            try:
                authors_list: list[str] = json.loads(authors_raw)
            except (json.JSONDecodeError, TypeError):
                authors_list = []
        elif isinstance(authors_raw, list):
            authors_list = authors_raw
        else:
            authors_list = []

        tags_raw = _col("tags")
        if isinstance(tags_raw, str):
            try:
                tags_list: list[str] = json.loads(tags_raw)
            except (json.JSONDecodeError, TypeError):
                tags_list = []
        elif isinstance(tags_raw, list):
            tags_list = tags_raw
        else:
            tags_list = []

        topics_raw = _col("topics")
        if isinstance(topics_raw, str):
            try:
                topics_list: list[str] = json.loads(topics_raw)
            except (json.JSONDecodeError, TypeError):
                topics_list = []
        elif isinstance(topics_raw, list):
            topics_list = topics_raw
        else:
            topics_list = []

        doc = Document(
            id=row["id"],
            file_path=row["file_path"],
            file_hash=row["file_hash"],
            file_size=row["file_size"],
            mime_type=_col("mime_type"),
            title=_col("title"),
            authors=authors_list,
            year=_col("year"),
            summary=_col("summary"),
            tags=tags_list,
            topics=topics_list,
            page_count=_col("page_count"),
            extraction_quality=_col("extraction_quality", 0.0),
            indexed_at=_col("indexed_at"),
            updated_at=_col("updated_at"),
        )
        documents.append(doc)

    # 2. Extract citations from each document's chunks
    doc_citations: dict[str, list] = {}  # doc_id -> list[Citation]
    for doc in documents:
        chunks = db.fetchall(
            "SELECT content FROM chunks WHERE document_id = ? ORDER BY chunk_index",
            (doc.id,),
        )
        full_text = "\n".join(c["content"] for c in chunks) if chunks else ""
        if full_text:
            citations = extract_citations(full_text)
            if citations:
                doc_citations[doc.id] = citations

    # 3. Match citations to documents and build edge list
    citation_edges: list[dict] = []
    for citing_id, citations in doc_citations.items():
        for cit in citations:
            matched_id = match_citation_to_document(cit, documents)
            if matched_id and matched_id != citing_id:
                citation_edges.append({
                    "from_doc_id": citing_id,
                    "to_doc_id": matched_id,
                })

    # 4. Build the graph
    doc_dicts = [
        {
            "doc_id": d.id,
            "title": d.title or "",
            "authors": d.authors,
            "year": d.year,
        }
        for d in documents
    ]

    graph = CitationGraph()
    graph.build_graph(doc_dicts, citation_edges)
    return graph


@citations_app.command("extract")
def citations_extract(
    doc_id: str = typer.Argument(..., help="Document UUID to extract citations from."),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Extract[/bold] citations from a single document.

    Reads all chunks belonging to the document, runs citation
    extraction, and displays each found citation with its type,
    authors, and year.

    Examples::

        rl citations extract abc-123-def
    """
    from src.citations.extractor import extract_citations, normalize_citation

    db = get_db(db_path)

    # Verify document exists
    doc = db.fetchone("SELECT id, title FROM documents WHERE id = ?", (doc_id,))
    if doc is None:
        db.close()
        err_console.print(f"[red]Document not found:[/red] {doc_id}")
        raise typer.Exit(code=1)

    # Fetch chunks
    chunks = db.fetchall(
        "SELECT content FROM chunks WHERE document_id = ? ORDER BY chunk_index",
        (doc_id,),
    )
    db.close()

    if not chunks:
        console.print(f"[yellow]No text content found for document:[/yellow] {doc_id}")
        raise typer.Exit(code=0)

    full_text = "\n".join(c["content"] for c in chunks)
    citations = extract_citations(full_text)

    if not citations:
        console.print(f"[yellow]No citations found in document:[/yellow] {doc['title'] or doc_id}")
        raise typer.Exit(code=0)

    # Build results table
    table = Table(
        title=f"Citations from '{doc['title'] or doc_id[:12]}'",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
        title_style="bold",
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Raw Text", max_width=40, no_wrap=False)
    table.add_column("Type", width=14)
    table.add_column("Authors", max_width=25)
    table.add_column("Year", justify="right", width=6)
    table.add_column("Normalized", max_width=35, no_wrap=False)

    for i, cit in enumerate(citations, 1):
        raw = cit.raw_text
        if len(raw) > 40:
            raw = raw[:37] + "..."
        authors_str = ", ".join(cit.authors) if cit.authors else "—"
        if len(authors_str) > 25:
            authors_str = authors_str[:22] + "..."
        year_str = str(cit.year) if cit.year else "—"
        normalized = normalize_citation(cit)

        table.add_row(
            str(i),
            raw,
            cit.citation_type.value,
            authors_str,
            year_str,
            normalized,
        )

    console.print()
    console.print(table)
    console.print(f"\n[dim]{len(citations)} citation(s) extracted[/dim]")


@citations_app.command("build")
def citations_build(
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Build[/bold] the citation graph from all documents.

    Pipeline:
    1. Read all documents from the database.
    2. Extract citations from each document's text.
    3. Fuzzy-match citations to document records.
    4. Build the CitationGraph.

    The graph is kept in memory for subsequent ``stats``,
    ``recommend``, and ``export`` commands.

    Examples::

        rl citations build
    """
    db = get_db(db_path)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Building citation graph...", total=None)
        graph = _build_citation_graph(db)

    db.close()

    console.print(
        Panel(
            f"[bold green]Citation graph built![/bold green]\n\n"
            f"  Nodes (papers):   [cyan]{graph.node_count}[/cyan]\n"
            f"  Edges (citations): [green]{graph.edge_count}[/green]",
            title="Citation Network",
            border_style="green",
        )
    )


@citations_app.command("stats")
def citations_stats(
    top_k: int = typer.Option(
        10, "--top-k", "-k", help="Number of top papers to show."
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Show citation network statistics[/bold].

    Displays the most-cited papers, top PageRank scores, and
    overall network metrics.

    Examples::

        rl citations stats
        rl citations stats --top-k 5
    """
    db = get_db(db_path)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Computing citation statistics...", total=None)
        graph = _build_citation_graph(db)

    db.close()

    if graph.node_count == 0:
        console.print("[yellow]No documents found. Run 'rl scan' first.[/yellow]")
        raise typer.Exit(code=0)

    # Summary metrics
    in_degree = graph.get_in_degree()
    pagerank = graph.get_pagerank()

    console.print()
    console.print(
        Panel(
            f"[bold]Network Overview[/bold]\n\n"
            f"  Papers:    [cyan]{graph.node_count}[/cyan]\n"
            f"  Citations: [green]{graph.edge_count}[/green]\n"
            f"  Density:   [cyan]{graph.graph.number_of_edges() / max(graph.node_count * (graph.node_count - 1), 1):.4f}[/cyan]",
            title="Citation Network Stats",
            border_style="blue",
        )
    )

    # Most cited (in-degree)
    sorted_cited = sorted(in_degree.items(), key=lambda x: x[1], reverse=True)
    if sorted_cited:
        cited_table = Table(
            title=f"Most Cited Papers (top {min(top_k, len(sorted_cited))})",
            show_header=True,
            header_style="bold cyan",
            border_style="blue",
            title_style="bold",
        )
        cited_table.add_column("#", style="dim", width=3)
        cited_table.add_column("Document ID", max_width=14)
        cited_table.add_column("Title", max_width=40, no_wrap=False)
        cited_table.add_column("Citations", justify="right", style="green", width=10)

        for i, (doc_id, count) in enumerate(sorted_cited[:top_k], 1):
            if count == 0:
                continue
            node_data = graph.graph.nodes.get(doc_id, {})
            title = node_data.get("title", "")
            if len(title) > 40:
                title = title[:37] + "..."
            cited_table.add_row(str(i), doc_id[:12] + "...", title, str(count))

        if cited_table.rows:
            console.print()
            console.print(cited_table)

    # PageRank top
    sorted_pr = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)
    if sorted_pr:
        pr_table = Table(
            title=f"PageRank Top {min(top_k, len(sorted_pr))}",
            show_header=True,
            header_style="bold cyan",
            border_style="blue",
            title_style="bold",
        )
        pr_table.add_column("#", style="dim", width=3)
        pr_table.add_column("Document ID", max_width=14)
        pr_table.add_column("Title", max_width=40, no_wrap=False)
        pr_table.add_column("PageRank", justify="right", style="green", width=10)

        for i, (doc_id, score) in enumerate(sorted_pr[:top_k], 1):
            node_data = graph.graph.nodes.get(doc_id, {})
            title = node_data.get("title", "")
            if len(title) > 40:
                title = title[:37] + "..."
            pr_table.add_row(str(i), doc_id[:12] + "...", title, f"{score:.6f}")

        if pr_table.rows:
            console.print()
            console.print(pr_table)


@citations_app.command("recommend")
def citations_recommend(
    doc_id: str = typer.Argument(..., help="Document UUID to get recommendations for."),
    top_k: int = typer.Option(
        5, "--top-k", "-k", help="Number of recommendations."
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Recommend[/bold] similar papers based on co-citation analysis.

    Finds papers that are frequently co-cited with the given document.

    Examples::

        rl citations recommend abc-123-def
        rl citations recommend abc-123-def --top-k 10
    """
    db = get_db(db_path)

    # Verify document exists
    doc = db.fetchone("SELECT id, title FROM documents WHERE id = ?", (doc_id,))
    if doc is None:
        db.close()
        err_console.print(f"[red]Document not found:[/red] {doc_id}")
        raise typer.Exit(code=1)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Building citation graph and computing recommendations...", total=None)
        graph = _build_citation_graph(db)

    db.close()

    recommendations = graph.get_recommendations(doc_id, top_k=top_k)

    if not recommendations:
        console.print(
            f"[yellow]No recommendations found for:[/yellow] "
            f"{doc['title'] or doc_id[:12]}"
        )
        raise typer.Exit(code=0)

    # Build recommendations table
    table = Table(
        title=f"Recommendations for '{doc['title'] or doc_id[:12]}'",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
        title_style="bold",
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Document ID", max_width=14)
    table.add_column("Title", max_width=35, no_wrap=False)
    table.add_column("Authors", max_width=25)
    table.add_column("Year", justify="right", width=6)
    table.add_column("Score", justify="right", style="green", width=8)

    for i, rec in enumerate(recommendations, 1):
        rid = rec["doc_id"]
        title = rec.get("title", "")
        if len(title) > 35:
            title = title[:32] + "..."
        authors = ", ".join(rec.get("authors", []))
        if len(authors) > 25:
            authors = authors[:22] + "..."
        year = str(rec["year"]) if rec.get("year") else "—"

        table.add_row(str(i), rid[:12] + "...", title, authors, year, str(rec["score"]))

    console.print()
    console.print(table)
    console.print(f"\n[dim]{len(recommendations)} recommendation(s)[/dim]")


@citations_app.command("export")
def citations_export(
    format: str = typer.Option(
        "json", "--format", "-f", help="Export format: json or gexf."
    ),
    output: Optional[str] = typer.Option(
        None, "--output", "-o", help="Output file path (stdout if omitted)."
    ),
    db_path: Optional[str] = typer.Option(
        None, "--db", help="Path to the SQLite database file."
    ),
) -> None:
    """[bold]Export[/bold] the citation graph as JSON or GEXF.

    JSON format produces a ``nodes``/``edges`` structure.
    GEXF format can be opened in Gephi for visual exploration.

    Examples::

        rl citations export --format json --output citations.json
        rl citations export --format gexf --output citations.gexf
        rl citations export --format json
    """
    valid_formats = {"json", "gexf"}
    if format not in valid_formats:
        err_console.print(
            f"[red]Invalid format:[/red] '{format}'. "
            f"Choose from: {', '.join(sorted(valid_formats))}"
        )
        raise typer.Exit(code=1)

    db = get_db(db_path)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Building citation graph...", total=None)
        graph = _build_citation_graph(db)

    db.close()

    if graph.node_count == 0:
        console.print("[yellow]No citation data to export. Run 'rl citations build' first.[/yellow]")
        raise typer.Exit(code=0)

    if format == "json":
        rendered = graph.export_to_json()
    else:
        # For GEXF, we need an output path
        if not output:
            err_console.print("[red]Error:[/red] --output is required for GEXF format.")
            raise typer.Exit(code=1)
        graph.export_to_gexf(output)
        console.print(
            f"[green]✓[/green] Exported {graph.node_count} nodes, "
            f"{graph.edge_count} edges to [cyan]{output}[/cyan] (GEXF)"
        )
        return

    # Output JSON
    if output:
        Path(output).write_text(rendered, encoding="utf-8")
        console.print(
            f"[green]✓[/green] Exported {graph.node_count} nodes, "
            f"{graph.edge_count} edges to [cyan]{output}[/cyan] (JSON)"
        )
    else:
        sys.stdout.write("\n" + rendered + "\n")
