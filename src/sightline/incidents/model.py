"""The incident a visibility series is computed for.

M3 generates incidents from events and player proximity and stores them in SQLite; the
engine needs only which duel, where in the tracking, and when.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Incident:
    """Players A and B in a duel, with contact at frame `t0_frame` of one match half.

    `player_a` and `player_b` are track ids of that half's tracking table (`track_id`),
    like the official's, not dataset person ids.
    """

    match_id: str
    half: int
    t0_frame: int
    player_a: int
    player_b: int

    def __post_init__(self) -> None:
        if not self.match_id:
            raise ValueError("an incident needs a match_id")
        if self.half not in (1, 2):
            raise ValueError(f"half must be 1 or 2, not {self.half}")
        if self.t0_frame < 0:
            raise ValueError(f"t0_frame must not be negative, not {self.t0_frame}")
        if self.player_a == self.player_b:
            raise ValueError(f"players A and B must differ, not both track {self.player_a}")
