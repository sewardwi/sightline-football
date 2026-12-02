"""The `sightline` command line.

Each pipeline command is a stub until its milestone lands (docs/ROADMAP_PHASE0.md).
A stub says which milestone builds it and exits with status 1, so a `make` pipeline
stops instead of silently passing.
"""

from typing import Annotated, NoReturn

import typer

from sightline import __version__

app = typer.Typer(
    name="sightline",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
labels_app = typer.Typer(no_args_is_help=True, help="Work with hand-tagged labels.")
app.add_typer(labels_app, name="labels")


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"sightline {__version__}")
        raise typer.Exit()


def _not_built(command: str, milestone: str) -> NoReturn:
    typer.echo(
        f"sightline {command} is not built yet: it arrives in milestone {milestone}.", err=True
    )
    raise typer.Exit(code=1)


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_show_version, is_eager=True, help="Show the version and exit."
        ),
    ] = False,
) -> None:
    """Referee visibility from tracking data (Phase 0 prototype)."""


@app.command()
def download() -> None:
    """Fetch SoccerTrack v2 tracking (GSR) and ball events (BAS). Stub until M1."""
    _not_built("download", "M1")


@app.command()
def ingest() -> None:
    """Convert GSR tracking to Parquet, load BAS events and clean tracks. Stub until M1."""
    _not_built("ingest", "M1")


@app.command()
def candidates() -> None:
    """Generate candidate duels from BAS events and player proximity. Stub until M3."""
    _not_built("candidates", "M3")


@app.command()
def serve() -> None:
    """Run the tagger and viewer backend. Stub until M4."""
    _not_built("serve", "M4")


@app.command()
def score() -> None:
    """Score visibility for every confirmed incident and tracked official. Stub until M5."""
    _not_built("score", "M5")


@app.command()
def figures() -> None:
    """Rebuild every figure and table in reports/. Stub until M5."""
    _not_built("figures", "M5")


@app.command()
def demo() -> None:
    """Run the demo viewer offline. Stub until M6."""
    _not_built("demo", "M6")


@labels_app.command("export")
def labels_export() -> None:
    """Export hand-tagged labels to CSV. Stub until M4."""
    _not_built("labels export", "M4")
