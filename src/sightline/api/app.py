"""The tagger's FastAPI app: the queue, one candidate's replay, and saving its label.

Routes, all JSON:

- `GET /api/progress`: how far tagging has got.
- `GET /api/next?skip=...`: the next untagged candidate in queue order, not in `skip`.
- `GET /api/incidents/{id}`: a candidate, its replay, what to start from, and its label.
- `PUT /api/incidents/{id}/label`: save the candidate's label, replacing any earlier one.

Labels live in the store (data/sightline.db), so they survive a restart. With `web_dir`,
the app also serves the built tagger (web/dist/) at `/`.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from sightline import __version__
from sightline.api.models import IncidentView, LabelIn, LabelOut, NextOut, ProgressOut
from sightline.api.replay import events, label_players, replay, suggestion
from sightline.config import Config
from sightline.incidents import labels
from sightline.incidents.store import StoredCandidate, queue_place, read_candidate


def create_app(
    cfg: Config, parquet_root: Path, db_path: Path, web_dir: Path | None = None
) -> FastAPI:
    """The app over the store at `db_path` and the Parquet under `parquet_root` (data/parquet/).

    Raises FileNotFoundError if there is no store.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"no store at {db_path}: run `sightline candidates`")
    app = FastAPI(title="Sightline tagger", version=__version__)

    def candidate(incident_id: int) -> StoredCandidate:
        stored = read_candidate(db_path, incident_id)
        if stored is None:
            raise HTTPException(status_code=404, detail=f"no candidate {incident_id}")
        return stored

    @app.get("/api/progress")
    def get_progress() -> ProgressOut:
        p = labels.progress(db_path)
        return ProgressOut(
            total=p.total,
            tagged=p.tagged,
            duels=p.duels,
            not_duels=p.not_duels,
            median_seconds_spent=p.median_seconds_spent,
        )

    @app.get("/api/next")
    def get_next(skip: Annotated[list[int] | None, Query()] = None) -> NextOut:
        return NextOut(incident_id=labels.next_unlabelled(db_path, set(skip or ())))

    @app.get("/api/incidents/{incident_id}")
    def get_incident(incident_id: int) -> IncidentView:
        stored = candidate(incident_id)
        c, i = stored.candidate, stored.candidate.incident
        shown = replay(cfg, parquet_root, stored)
        saved = labels.read_label(db_path, incident_id)
        return IncidentView(
            incident_id=incident_id,
            place=queue_place(db_path, incident_id),
            total=labels.progress(db_path).total,
            match_id=i.match_id,
            half=i.half,
            source=c.source.value,
            rank_score=stored.rank_score,
            t0_frame=i.t0_frame,
            player_a=i.player_a,
            player_b=i.player_b,
            distance_m=c.distance_m,
            logged_frame=c.logged_frame,
            whistle_frame=c.whistle_frame,
            ball_z_m=c.ball_z_m,
            events=events(stored),
            fps=cfg.tracking.fps,
            pitch_length_m=cfg.pitch.length_m,
            pitch_width_m=cfg.pitch.width_m,
            first_frame=shown.first_frame,
            last_frame=shown.last_frame,
            people=shown.people,
            ball=shown.ball,
            suggested=suggestion(stored),
            label=None if saved is None else _out(saved),
        )

    @app.put("/api/incidents/{incident_id}/label")
    def put_label(incident_id: int, body: LabelIn) -> LabelOut:
        stored = candidate(incident_id)
        shown = replay(cfg, parquet_root, stored)
        try:
            person_a, person_b = label_players(
                parquet_root,
                stored,
                (shown.first_frame, shown.last_frame),
                body.is_duel,
                body.t0_frame,
                body.player_a,
                body.player_b,
            )
            label = labels.Label(
                incident_id=incident_id,
                is_duel=body.is_duel,
                confidence=body.confidence,
                tagged_at=datetime.now(UTC).isoformat(timespec="seconds"),
                t0_frame=body.t0_frame,
                player_a=body.player_a,
                player_b=body.player_b,
                person_a=person_a,
                person_b=person_b,
                outcome=body.outcome,
                contact_type=body.contact_type,
                notes=body.notes,
                seconds_spent=body.seconds_spent,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        labels.save_label(db_path, label)
        return _out(label)

    if web_dir is not None and (web_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app


def _out(label: labels.Label) -> LabelOut:
    return LabelOut(
        is_duel=label.is_duel,
        confidence=label.confidence,
        t0_frame=label.t0_frame,
        player_a=label.player_a,
        player_b=label.player_b,
        outcome=label.outcome,
        contact_type=label.contact_type,
        notes=label.notes,
        seconds_spent=label.seconds_spent,
        person_a=label.person_a,
        person_b=label.person_b,
        tagged_at=label.tagged_at,
    )
