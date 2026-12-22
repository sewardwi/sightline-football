"""The incident a visibility series is computed for."""

import pytest

from sightline.incidents.model import Incident


def test_incident_holds_a_duel_at_a_frame() -> None:
    incident = Incident("DFL-MAT-J03WN1", 2, t0_frame=38_102, player_a=11, player_b=24)
    assert (incident.match_id, incident.half, incident.t0_frame) == ("DFL-MAT-J03WN1", 2, 38_102)
    assert (incident.player_a, incident.player_b) == (11, 24)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        pytest.param(("m", 1, 100, 4, 4), "differ", id="A is B"),
        pytest.param(("m", 3, 100, 4, 5), "half", id="third half"),
        pytest.param(("m", 1, -1, 4, 5), "t0", id="negative t0"),
        pytest.param(("", 1, 100, 4, 5), "match", id="no match id"),
    ],
)
def test_rejects_an_impossible_incident(args: tuple[str, int, int, int, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Incident(*args)
