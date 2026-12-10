"""Regenerate tests/fixtures/dfl/visibility_snapshots.json from the committed DFL clip.

Run `uv run python tests/fixtures/make_visibility_snapshots.py`, then log in
docs/DECISIONS.md why the V series changed: the snapshot test exists to make every change
to them deliberate.

The five incidents are the clip's five `TacklingGame` events: the winner is player A, the
loser player B, and t0 is the frame nearest the event's logged time (DFL events carry no
synchronised contact frame, so t0 is approximate). Each is scored for the referee and
both assistants with the default config. The first, at frame 37,535, has a window that
starts before the clip does, so its first 23 frames are missing.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

from sightline.config import load_config
from sightline.data.tracks import OFFICIAL_ROLES, HalfTrack
from sightline.incidents.model import Incident
from sightline.visibility.engine import visibility_series

HERE = Path(__file__).parent / "dfl"
SNAPSHOTS = HERE / "visibility_snapshots.json"


def main() -> None:
    cfg = load_config()
    track = HalfTrack.read(HERE / "clip_tracks.parquet")
    track_of = dict(track.table.select("person_id", "track_id").unique().iter_rows())
    officials = (
        track.table.filter(pl.col("role").is_in(OFFICIAL_ROLES))
        .select("track_id")
        .unique()
        .sort("track_id")["track_id"]
        .to_list()
    )
    events = pl.read_parquet(HERE / "clip_events.parquet").filter(pl.col("label") == "TacklingGame")
    snapshots = []
    for event in events.sort("frame").iter_rows(named=True):
        duel = json.loads(event["attributes"])["TacklingGame"]
        incident = Incident(
            track.match_id,
            track.half,
            t0_frame=event["frame"],
            player_a=track_of[duel["Winner"]],
            player_b=track_of[duel["Loser"]],
        )
        for official in officials:
            series = visibility_series(track, incident, official, cfg)
            draws = series.v_mean_draws
            snapshots.append(
                {
                    "event_id": event["event_id"],
                    "t0_frame": incident.t0_frame,
                    "player_a": incident.player_a,
                    "player_b": incident.player_b,
                    "official_track_id": official,
                    "official_role": series.official_role,
                    "v": [None if np.isnan(v) else round(float(v), 6) for v in series.v],
                    "v_mean": round(series.v_mean, 9),
                    "v_mean_draws_p10": round(float(np.percentile(draws, 10)), 9),
                    "v_mean_draws_p90": round(float(np.percentile(draws, 90)), 9),
                }
            )
    document = {
        "match_id": track.match_id,
        "half": track.half,
        "about": "V series of five real incidents; see tests/fixtures/make_visibility_snapshots.py",
        "snapshots": snapshots,
    }
    SNAPSHOTS.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(snapshots)} series to {SNAPSHOTS}")


if __name__ == "__main__":
    main()
