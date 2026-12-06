"""The `sightline` command line.

Pipeline commands not built yet are stubs (docs/ROADMAP_PHASE0.md): a stub says which
milestone builds it and exits with status 1, so a `make` pipeline stops instead of
silently passing.
"""

from pathlib import Path
from typing import Annotated, NoReturn

import typer

from sightline import __version__, paths
from sightline.config import DEFAULT_CONFIG_PATH, Config, load_config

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


def _config(ctx: typer.Context) -> Config:
    path = ctx.obj if isinstance(ctx.obj, Path) else DEFAULT_CONFIG_PATH
    return load_config(path)


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        Path,
        typer.Option("--config", help="Config file to use.", exists=True, dir_okay=False),
    ] = DEFAULT_CONFIG_PATH,
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_show_version, is_eager=True, help="Show the version and exit."
        ),
    ] = False,
) -> None:
    """Referee visibility from tracking data (Phase 0 prototype)."""
    ctx.obj = config


MatchOption = Annotated[
    list[str] | None,
    typer.Option("--match", help="Only this match id; repeat for more. Default: all matches."),
]


@app.command()
def download(
    ctx: typer.Context,
    match: MatchOption = None,
    video: Annotated[
        list[str] | None,
        typer.Option("--video", help="Also fetch this match's videos (~7 GB); repeatable."),
    ] = None,
) -> None:
    """Fetch SoccerTrack v2 game state, ball-action events and ball tracks into data/raw/."""
    from huggingface_hub.errors import GatedRepoError

    from sightline.data.download import download as fetch

    cfg = _config(ctx)
    try:
        fetch(cfg.dataset, paths.RAW_DIR, match or (), video or ())
    except GatedRepoError:
        typer.echo(
            f"No access to {cfg.dataset.repo_id}. Accept its terms at "
            f"https://huggingface.co/datasets/{cfg.dataset.repo_id}, then run "
            "`uv run hf auth login` with a Read token.",
            err=True,
        )
        raise typer.Exit(code=1) from None
    typer.echo(f"Downloaded to {paths.RAW_DIR}")


@app.command()
def ingest(ctx: typer.Context, match: MatchOption = None) -> None:
    """Convert game state to cleaned Parquet tracks, load events, and write the ingest report."""
    from sightline.data.ingest import HalfSummary
    from sightline.data.ingest import ingest as run_ingest

    def progress(h: HalfSummary) -> None:
        typer.echo(f"{h.match_id} half {h.half}: {h.rows:,} rows, {h.frames_with_people:,} frames")

    try:
        result = run_ingest(
            _config(ctx), paths.RAW_DIR, paths.PARQUET_DIR, paths.REPORTS_DIR, match or (), progress
        )
    except FileNotFoundError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    typer.echo(
        f"Ingested {len(result.halves)} halves to {paths.PARQUET_DIR}; "
        f"peak memory {result.peak_memory_bytes / 1e9:.2f} GB. Report: {result.report_path}"
    )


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
