"""The incident a visibility series is computed for: a duel, or a player against the ball."""

import math

import pytest

from sightline.incidents.model import Incident


def test_incident_holds_a_duel_at_a_frame() -> None:
    incident = Incident("DFL-MAT-J03WN1", 2, t0_frame=38_102, player_a=11, player_b=24)
    assert (incident.match_id, incident.half, incident.t0_frame) == ("DFL-MAT-J03WN1", 2, 38_102)
    assert (incident.player_a, incident.player_b) == (11, 24)
    assert incident.ball_offset_m is None
    assert not incident.against_ball


def test_the_ball_can_stand_in_for_b() -> None:
    incident = Incident("m", 1, 100, player_a=4, player_b=None, ball_offset_m=(0.2, -0.1))
    assert incident.against_ball
    assert incident.ball_offset_m == (0.2, -0.1)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        pytest.param(("m", 1, 100, 4, 4), "differ", id="A is B"),
        pytest.param(("m", 3, 100, 4, 5), "half", id="third half"),
        pytest.param(("m", 1, -1, 4, 5), "t0", id="negative t0"),
        pytest.param(("", 1, 100, 4, 5), "match", id="no match id"),
        pytest.param(("m", 1, 100, 4, None), "ball", id="no B and no ball"),
        pytest.param(("m", 1, 100, 4, 5, (0.2, 0.0)), "ball", id="both B and the ball"),
        pytest.param(("m", 1, 100, 4, None, (0.0, 0.0)), "offset", id="the ball on A"),
        pytest.param(("m", 1, 100, 4, None, (math.nan, 0.2)), "offset", id="no offset"),
    ],
)
def test_rejects_an_impossible_incident(args: tuple[object, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Incident(*args)  # type: ignore[arg-type]
