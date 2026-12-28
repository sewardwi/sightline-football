"""What the tagger's API sends and receives, as JSON.

`web/src/types.ts` mirrors these models for the front end; change both together.
"""

from pydantic import BaseModel, ConfigDict, Field

from sightline.incidents.labels import ContactType, Outcome


class EventRef(BaseModel):
    """A dataset event the candidate was built from or absorbed."""

    event_id: int
    label: str


class Person(BaseModel):
    """One tracked person over the replay: a position per frame, null where untracked."""

    track_id: int
    role: str  # player, goalkeeper, referee, assistant_referee
    team: str | None  # left or right; null for officials
    jersey: int | None
    x_m: list[float | None]
    y_m: list[float | None]


class BallPath(BaseModel):
    """The ball over the replay, null where untracked."""

    x_m: list[float | None]
    y_m: list[float | None]
    z_m: list[float | None]
    alive: list[bool]  # in play


class Suggested(BaseModel):
    """What the tagger starts from: the candidate's own t0, A and B, and DFL's decision."""

    t0_frame: int
    player_a: int
    player_b: int | None  # null: the ball stands in for B
    outcome: Outcome  # foul_given if a DFL Foul is linked to the candidate, else play_on
    contact_type: ContactType | None


class LabelIn(BaseModel):
    """A label as the tagger submits it."""

    model_config = ConfigDict(extra="forbid")

    is_duel: bool
    confidence: int = Field(ge=1, le=3)
    t0_frame: int | None = None
    player_a: int | None = None
    player_b: int | None = None  # with is_duel, null means the ball stands in for B
    outcome: Outcome | None = None
    contact_type: ContactType | None = None
    notes: str = Field(default="", max_length=2000)
    seconds_spent: float | None = Field(default=None, ge=0)


class LabelOut(LabelIn):
    """A saved label."""

    person_a: str | None
    person_b: str | None
    tagged_at: str


class IncidentView(BaseModel):
    """Everything the tagger shows for one candidate."""

    incident_id: int
    place: int  # in the tagging queue, from 1
    total: int  # candidates in the queue
    match_id: str
    half: int
    source: str
    rank_score: float
    t0_frame: int
    player_a: int
    player_b: int | None
    distance_m: float
    logged_frame: int | None
    whistle_frame: int | None
    ball_z_m: float | None
    events: list[EventRef]
    fps: int
    pitch_length_m: float
    pitch_width_m: float
    first_frame: int  # the replay, inclusive
    last_frame: int
    people: list[Person]
    ball: BallPath
    suggested: Suggested
    label: LabelOut | None


class ProgressOut(BaseModel):
    total: int
    tagged: int
    duels: int
    not_duels: int
    median_seconds_spent: float | None


class NextOut(BaseModel):
    incident_id: int | None  # null once every candidate is tagged
