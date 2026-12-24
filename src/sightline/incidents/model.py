"""The incident a visibility series is computed for, and the candidates M3 generates.

The engine needs only who, where in the tracking, and when: an `Incident`. A `Candidate`
is an incident proposed for tagging, with where it came from and the evidence behind its
contact frame; the store (`incidents.store`) gives each one an id and a place in the
tagging queue.
"""

import math
from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class Incident:
    """Contact at frame `t0_frame` of one match half: players A and B, or A and the ball.

    `player_a` and `player_b` are track ids of that half's tracking table (`track_id`),
    like the official's, not dataset person ids. In a handball the ball stands in for B:
    `player_b` is None, and `ball_offset_m` is the ball's position minus A's at t0, in
    metres. The contact zone then keeps that offset from A over the whole window, so it
    moves with A as B would; the ball itself blocks no one's view.
    """

    match_id: str
    half: int
    t0_frame: int
    player_a: int
    player_b: int | None
    ball_offset_m: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not self.match_id:
            raise ValueError("an incident needs a match_id")
        if self.half not in (1, 2):
            raise ValueError(f"half must be 1 or 2, not {self.half}")
        if self.t0_frame < 0:
            raise ValueError(f"t0_frame must not be negative, not {self.t0_frame}")
        if self.player_a == self.player_b:
            raise ValueError(f"players A and B must differ, not both track {self.player_a}")
        if (self.player_b is None) == (self.ball_offset_m is None):
            raise ValueError("an incident needs either player B or the ball, not both or neither")
        if self.ball_offset_m is not None:
            dx, dy = self.ball_offset_m
            if not (math.isfinite(dx) and math.isfinite(dy)) or (dx, dy) == (0.0, 0.0):
                raise ValueError(f"the ball's offset from A must be finite and not 0: {dx}, {dy}")

    @property
    def against_ball(self) -> bool:
        """Whether the ball stands in for player B (a handball)."""
        return self.player_b is None


class Source(StrEnum):
    """Where a candidate came from, most trusted first.

    DFL_FOUL: a DFL `Foul` (a foul the referee gave); A fouled B.
    DFL_HANDBALL: a DFL `Foul` for handball; A handled the ball, which stands in for B.
    DFL_TACKLE: a DFL `TacklingGame`; A won the duel against B.
    PROXIMITY: two opponents close together and closing fast in the tracking; A closed faster.
    """

    DFL_FOUL = "dfl_foul"
    DFL_HANDBALL = "dfl_handball"
    DFL_TACKLE = "dfl_tackle"
    PROXIMITY = "proximity"

    @property
    def priority(self) -> int:
        """0 for the most trusted source; a duplicate keeps the candidate with the lowest."""
        return list(Source).index(self)


@dataclass(frozen=True)
class SourceEvent:
    """A dataset event a candidate was built from or absorbed."""

    event_id: int
    label: str  # the event's kind, e.g. "Foul", "TacklingGame", "FreeKick"


@dataclass(frozen=True)
class Candidate:
    """A proposed incident: an incident, its source, and how its contact frame was found.

    t0 is the frame where A and B (or A and the ball) are closest within the frames
    searched (`search_first_frame` to `search_last_frame`). `distance_m` is how far apart
    they are there, and (`x_m`, `y_m`) their midpoint, in `zone` of the pitch.
    """

    incident: Incident
    source: Source
    person_a: str  # the dataset's id for player A, e.g. a DFL PersonId
    person_b: str | None  # None when the ball stands in for B
    distance_m: float
    x_m: float
    y_m: float
    zone: str
    search_first_frame: int
    search_last_frame: int
    logged_frame: int | None = None  # the source event's logged frame; None for proximity
    whistle_frame: int | None = None  # fouls and handballs: the frame the ball went dead
    closing_speed_mps: float | None = None  # proximity: the fastest the pair closed
    ball_z_m: float | None = None  # handballs: the ball's height at t0
    events: tuple[SourceEvent, ...] = ()

    def __post_init__(self) -> None:
        if not self.search_first_frame <= self.incident.t0_frame <= self.search_last_frame:
            raise ValueError(
                f"t0 {self.incident.t0_frame} lies outside the frames searched "
                f"({self.search_first_frame} to {self.search_last_frame})"
            )
        if self.person_a == self.person_b:
            raise ValueError(f"players A and B are the same person: {self.person_a}")
        if (self.person_b is None) != self.incident.against_ball:
            raise ValueError("person B must be named exactly when B is a player, not the ball")

    @property
    def pair(self) -> frozenset[int | None]:
        """A and B's track ids, in no order; None stands for the ball."""
        return frozenset((self.incident.player_a, self.incident.player_b))
