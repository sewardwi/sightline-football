"""Properties of V on random scenes (Hypothesis).

Hypothesis draws a seed and the scene's shape; NumPy draws continuous positions from the
seed, as in tests/data/test_tracks.py, so scenes don't sit exactly on a tangency where
rounding would decide the answer.
"""

from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
from hypothesis import given, settings
from hypothesis import strategies as st

from sightline.config import load_config
from sightline.data.tracks import HalfTrack
from sightline.incidents.model import Incident
from sightline.visibility.contact import contact_points
from sightline.visibility.engine import visibility_series, visible_points
from support.scenes import FIRST_OTHER, OFFICIAL, A, B, track_table

CFG = load_config()
FloatArray = npt.NDArray[np.float64]
SEEDS = st.integers(0, 2**32 - 1)


@dataclass(frozen=True)
class Scene:
    eye_xy: FloatArray  # (2,)
    a_xy: FloatArray  # (2,)
    b_xy: FloatArray  # (2,)
    others_xy: FloatArray  # (M, 2)
    heights_m: FloatArray  # (2 + M,): A, B, then the others

    def visible(self) -> npt.NDArray[np.bool_]:
        centres = np.vstack([self.a_xy, self.b_xy, self.others_xy])
        eye = np.array([*self.eye_xy, CFG.official.eye_height_m])
        points = contact_points(self.a_xy, self.b_xy, CFG.contact)
        radii = np.full(len(centres), CFG.body.radius_m)
        return visible_points(eye, points, centres, radii, self.heights_m)

    def moved(self, rotation: FloatArray, shift: FloatArray) -> "Scene":
        def move(xy: FloatArray) -> FloatArray:
            return xy @ rotation.T + shift

        return replace(
            self,
            eye_xy=move(self.eye_xy),
            a_xy=move(self.a_xy),
            b_xy=move(self.b_xy),
            others_xy=move(self.others_xy),
        )


def _scene(seed: int, n_others: int) -> Scene:
    """A duel somewhere on the pitch, an official 2-40 m away, and others crowding round."""
    rng = np.random.default_rng(seed)
    a_xy = rng.uniform([-50, -32], [50, 32])
    b_xy = a_xy + _unit(rng) * rng.uniform(0.2, 2.5)
    midpoint = (a_xy + b_xy) / 2
    eye_xy = midpoint + _unit(rng) * rng.uniform(2, 40)
    # Others between the official and the duel, where they can block, and around it.
    along = rng.uniform(-0.2, 1.2, (n_others, 1))
    others_xy = eye_xy + along * (midpoint - eye_xy) + rng.normal(0, 1.0, (n_others, 2))
    heights_m = np.concatenate([[CFG.body.height_m] * 2, rng.uniform(0.5, 2.2, n_others)])
    return Scene(eye_xy, a_xy, b_xy, others_xy.reshape(-1, 2), heights_m)


def _unit(rng: np.random.Generator) -> FloatArray:
    angle = rng.uniform(0, 2 * np.pi)
    return np.array([np.cos(angle), np.sin(angle)])


def _rotation(angle: float) -> FloatArray:
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


@settings(max_examples=100, deadline=None)
@given(seed=SEEDS, n_others=st.integers(0, 12), n_frames=st.integers(1, 80))
def test_v_is_a_share_in_every_frame(seed: int, n_others: int, n_frames: int) -> None:
    """Through the whole engine: people wander about and sometimes drop out."""
    rng = np.random.default_rng(seed)
    scene = _scene(seed, n_others)
    start = {OFFICIAL: scene.eye_xy, A: scene.a_xy, B: scene.b_xy}
    start |= {FIRST_OTHER + i: xy for i, xy in enumerate(scene.others_xy)}
    walks = {
        track_id: xy + np.cumsum(rng.normal(0, 0.1, (n_frames, 2)), axis=0)
        for track_id, xy in start.items()
    }
    absent = {t: set(np.flatnonzero(rng.random(n_frames) < 0.1).tolist()) for t in walks}
    for frames in absent.values():
        frames.discard(int(rng.integers(n_frames)))  # every track keeps a row in the half
    table = track_table(walks, {OFFICIAL: "referee"}, range(n_frames), absent)
    t0 = int(rng.integers(0, n_frames + 30))
    series = visibility_series(HalfTrack(table), Incident("SYNTHETIC", 1, t0, A, B), OFFICIAL, CFG)
    scored = series.v[~series.missing]
    assert ((scored >= 0) & (scored <= 1)).all()
    assert np.isnan(series.v[series.missing]).all()
    np.testing.assert_array_equal(scored, series.visible[~series.missing].mean(axis=1))


@settings(max_examples=200, deadline=None)
@given(
    seed=SEEDS,
    n_others=st.integers(0, 12),
    angle=st.floats(-np.pi, np.pi),
    shift=st.tuples(st.floats(-60, 60), st.floats(-60, 60)),
)
def test_rotating_or_translating_the_scene_leaves_v_unchanged(
    seed: int, n_others: int, angle: float, shift: tuple[float, float]
) -> None:
    scene = _scene(seed, n_others)
    moved = scene.moved(_rotation(angle), np.array(shift))
    np.testing.assert_array_equal(moved.visible(), scene.visible())


@settings(max_examples=200, deadline=None)
@given(seed=SEEDS, n_others=st.integers(0, 12))
def test_adding_a_body_never_increases_v(seed: int, n_others: int) -> None:
    scene = _scene(seed, n_others + 1)
    without_last = replace(scene, others_xy=scene.others_xy[:-1], heights_m=scene.heights_m[:-1])
    before, after = without_last.visible(), scene.visible()
    assert not (after & ~before).any()  # no point the extra body's arrival makes visible


@settings(max_examples=200, deadline=None)
@given(
    seed=SEEDS,
    n_others=st.integers(0, 12),
    which=st.integers(0, 13),
    raise_m=st.floats(0.0, 1.0),
)
def test_raising_a_body_never_increases_v(
    seed: int, n_others: int, which: int, raise_m: float
) -> None:
    scene = _scene(seed, n_others)
    heights_m = scene.heights_m.copy()
    heights_m[which % len(heights_m)] += raise_m  # A and B can grow too
    taller = replace(scene, heights_m=heights_m)
    assert not (taller.visible() & ~scene.visible()).any()


@settings(max_examples=200, deadline=None)
@given(
    seed=SEEDS,
    ab_m=st.floats(2 * CFG.body.radius_m + 0.01, 3.0),
    distance_m=st.floats(1.0, 50.0),
    side=st.sampled_from([-1.0, 1.0]),
)
def test_side_on_with_nobody_else_sees_everything(
    seed: int, ab_m: float, distance_m: float, side: float
) -> None:
    """Side-on: on the line through the A-B midpoint perpendicular to A -> B."""
    rng = np.random.default_rng(seed)
    direction = _unit(rng)
    a_xy = rng.uniform([-50, -32], [50, 32])
    b_xy = a_xy + direction * ab_m
    perpendicular = np.array([-direction[1], direction[0]])
    eye_xy = (a_xy + b_xy) / 2 + side * distance_m * perpendicular
    heights_m = np.full(2, CFG.body.height_m)
    scene = Scene(eye_xy, a_xy, b_xy, np.zeros((0, 2)), heights_m)
    assert scene.visible().all()


@settings(max_examples=200, deadline=None)
@given(seed=SEEDS, n_others=st.integers(0, 12), inside_m=st.floats(0.0, 0.29))
def test_a_body_overlapping_the_official_blocks_only_its_own_side(
    seed: int, n_others: int, inside_m: float
) -> None:
    """With the eye inside a body's footprint, the body blocks every sight line heading to
    its side (its top is above the eye) and changes nothing heading away from it."""
    scene = _scene(seed, n_others)
    centre_xy = scene.eye_xy + _unit(np.random.default_rng([seed, 1])) * inside_m
    overlapped = replace(
        scene,
        others_xy=np.vstack([scene.others_xy, centre_xy]),
        heights_m=np.append(scene.heights_m, CFG.body.height_m),
    )
    points = contact_points(scene.a_xy, scene.b_xy, CFG.contact)
    toward = (points[:, :2] - scene.eye_xy) @ (centre_xy - scene.eye_xy)
    before, after = scene.visible(), overlapped.visible()
    away = toward < -1e-9
    np.testing.assert_array_equal(after[away], before[away])
    assert not after[toward > 1e-9].any()
