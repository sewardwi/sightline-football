"""The `sightline` command line.

Pipeline commands not built yet are stubs (docs/ROADMAP_PHASE0.md): a stub says which
milestone builds it and exits with status 1, so a `make` pipeline stops instead of
silently passing.
"""

from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from sightline import __version__, paths
from sightline.config import DEFAULT_CONFIG_PATH, Config, load_config
from sightline.data.datasets import Dataset, dataset_dir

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


DatasetArgument = Annotated[
    Dataset, typer.Argument(help="Which dataset: soccertrack (SoccerTrack v2) or dfl (DFL).")
]
MatchOption = Annotated[
    list[str] | None,
    typer.Option("--match", help="Only this match id; repeat for more. Default: all matches."),
]


@app.command()
def download(
    ctx: typer.Context,
    dataset: DatasetArgument,
    match: MatchOption = None,
    video: Annotated[
        list[str] | None,
        typer.Option(
            "--video", help="SoccerTrack v2 only: also fetch this match's videos (~7 GB)."
        ),
    ] = None,
) -> None:
    """Fetch a dataset's raw files into data/raw/<dataset>/.

    soccertrack: game state, ball-action events and ball tracks from Hugging Face.

    dfl: match information, events and positions from figshare, MD5-checked.
    """
    cfg = _config(ctx)
    dest = dataset_dir(paths.RAW_DIR, dataset)
    if dataset is Dataset.DFL:
        if video:
            typer.echo("--video applies to SoccerTrack v2 only; DFL has no video.", err=True)
            raise typer.Exit(code=2)
        _download_dfl(cfg, dest, match or ())
    else:
        _download_soccertrack(cfg, dest, match or (), video or ())
    typer.echo(f"Downloaded {dataset.display_name} to {dest}")


def _download_soccertrack(
    cfg: Config, dest: Path, matches: Sequence[str], videos: Sequence[str]
) -> None:
    from huggingface_hub.errors import GatedRepoError

    from sightline.data.soccertrack import download as soccertrack_download

    repo_id = cfg.datasets.soccertrack.repo_id
    try:
        soccertrack_download.download(cfg.datasets.soccertrack, dest, matches, videos)
    except GatedRepoError:
        typer.echo(
            f"No access to {repo_id}. Accept its terms at "
            f"https://huggingface.co/datasets/{repo_id}, then run "
            "`uv run hf auth login` with a Read token.",
            err=True,
        )
        raise typer.Exit(code=1) from None


def _download_dfl(cfg: Config, dest: Path, matches: Sequence[str]) -> None:
    from sightline.data.dfl import download as dfl_download

    def progress(f: dfl_download.RemoteFile, fetched: bool) -> None:
        state = "downloaded" if fetched else "already here"
        size = f"{f.size / 1e6:,.1f} MB" if f.size >= 1e6 else f"{f.size / 1e3:,.1f} kB"
        typer.echo(f"{f.name}: {state} ({size}, MD5 checked)")

    try:
        dfl_download.download(cfg.datasets.dfl, dest, matches, progress)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None


@app.command()
def ingest(ctx: typer.Context, dataset: DatasetArgument, match: MatchOption = None) -> None:
    """Convert a dataset to cleaned Parquet tracks and events, and write its ingest report.

    Reads data/raw/<dataset>/, writes data/parquet/<dataset>/ and
    reports/ingest_report_<dataset>.md.
    """
    from sightline.data.dfl.ingest import ingest as ingest_dfl
    from sightline.data.soccertrack.ingest import ingest as ingest_soccertrack
    from sightline.data.summary import HalfSummary, IngestOutcome

    run_ingest: Callable[..., IngestOutcome] = (
        ingest_dfl if dataset is Dataset.DFL else ingest_soccertrack
    )

    def progress(h: HalfSummary) -> None:
        typer.echo(f"{h.match_id} half {h.half}: {h.rows:,} rows, {h.frames_with_people:,} frames")

    parquet_dir = dataset_dir(paths.PARQUET_DIR, dataset)
    try:
        result = run_ingest(
            _config(ctx),
            dataset_dir(paths.RAW_DIR, dataset),
            parquet_dir,
            paths.REPORTS_DIR,
            match or (),
            progress,
        )
    except FileNotFoundError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    typer.echo(
        f"Ingested {len(result.halves)} {dataset.display_name} halves to {parquet_dir}; "
        f"peak memory {result.peak_memory_bytes / 1e9:.2f} GB. Report: {result.report_path}"
    )


@app.command()
def candidates(ctx: typer.Context) -> None:
    """Generate candidates for tagging, from the DFL matches that track officials.

    Tackles, fouls, handballs and proximity encounters, each with a contact frame found in
    the tracking. Reads data/parquet/dfl/; replaces the candidates in data/sightline.db and
    writes reports/candidates_report.md.
    """
    from sightline.incidents.generate import HalfCandidates, NoOfficialsError, generate
    from sightline.incidents.store import LabelsExistError

    def progress(h: HalfCandidates) -> None:
        typer.echo(f"{h.match_id} half {h.half}: {len(h.candidates):,} candidates before merging")

    try:
        result = generate(
            _config(ctx),
            dataset_dir(paths.PARQUET_DIR, Dataset.DFL),
            paths.DB_PATH,
            paths.REPORTS_DIR,
            progress,
        )
    except (FileNotFoundError, NoOfficialsError, LabelsExistError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    sources = Counter(s.candidate.source.value for s in result.stored)
    by_source = ", ".join(f"{n:,} {source}" for source, n in sorted(sources.items()))
    typer.echo(
        f"Stored {len(result.stored):,} candidates ({by_source}) from "
        f"{len(result.matches)} matches in {result.db_path}. Report: {result.report_path}"
    )


@app.command()
def serve(
    ctx: typer.Context,
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
) -> None:
    """Run the tagger: its API and the built web app (web/dist/), at http://127.0.0.1:8000.

    Shows the candidates in data/sightline.db in queue order and saves labels there. Build
    the web app first with `make web`; `make serve` does both.
    """
    import uvicorn

    from sightline.api.app import create_app

    try:
        api = create_app(_config(ctx), paths.PARQUET_DIR, paths.DB_PATH, paths.WEB_DIST)
    except FileNotFoundError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    if not (paths.WEB_DIST / "index.html").exists():
        typer.echo(
            f"The web app isn't built ({paths.WEB_DIST}): run `make web`. Serving the API only.",
            err=True,
        )
    typer.echo(f"Tagger at http://{host}:{port}/ (Ctrl+C to stop)")
    uvicorn.run(api, host=host, port=port, log_level="warning")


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
def labels_export(
    out: Annotated[
        Path | None,
        typer.Option("--out", help="CSV to write. Default: data/labels.csv.", dir_okay=False),
    ] = None,
) -> None:
    """Export hand-tagged labels to CSV, beside each candidate's own t0, A and B."""
    from sightline.incidents.labels import export_labels

    out = out or paths.LABELS_CSV
    try:
        n = export_labels(paths.DB_PATH, out)
    except FileNotFoundError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Exported {n:,} labels to {out}")
