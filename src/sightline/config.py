"""Typed, validated access to config/default.yaml.

Every physical constant and threshold lives in the YAML file, never in code. This
module only defines the file's shape and rejects values the engine cannot use:
unknown keys, NaN or infinite numbers, non-positive lengths, shares outside [0, 1],
coincident contact-zone points, and a window that is not a whole number of frames.
"""

import hashlib
import itertools
import math
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.yaml"

Share = Annotated[float, Field(ge=0, le=1)]
Percentile = Annotated[float, Field(ge=0, le=100)]


class _Section(BaseModel):
    """Base for every config section: unknown keys are errors and values are read-only."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class SoccerTrackConfig(_Section):
    """SoccerTrack v2: the Hugging Face dataset and the exact revision to download."""

    repo_id: Annotated[str, Field(min_length=1)]
    revision: Annotated[str, Field(min_length=1)]


class DflConfig(_Section):
    """DFL open data (Bassek et al. 2025): the figshare article and the exact version."""

    figshare_article_id: PositiveInt
    figshare_version: PositiveInt


class DatasetsConfig(_Section):
    """Where each source dataset is downloaded from, one section per dataset."""

    soccertrack: SoccerTrackConfig
    dfl: DflConfig


class TrackingConfig(_Section):
    """Properties of the tracking data and how tracks are cleaned."""

    fps: PositiveInt
    max_interp_gap_frames: NonNegativeInt
    velocity_window_frames: PositiveInt

    @model_validator(mode="after")
    def _check_velocity_window(self) -> Self:
        if self.velocity_window_frames < 3 or self.velocity_window_frames % 2 == 0:
            raise ValueError("velocity_window_frames must be odd and at least 3 (centred)")
        return self


class PitchConfig(_Section):
    """Pitch size in metres; coordinates are centre-origin."""

    length_m: PositiveFloat
    width_m: PositiveFloat


class BodyConfig(_Section):
    """Phase 0 body model: a vertical cylinder at each tracked foot position."""

    radius_m: PositiveFloat
    height_m: PositiveFloat


class OfficialConfig(_Section):
    """The official's viewpoint."""

    eye_height_m: PositiveFloat


class ContactConfig(_Section):
    """Sample grid on the contact zone between duel players A and B.

    `n_offsets` points spread from -half_width_m to +half_width_m along the line
    through the A-B midpoint perpendicular to A->B, each sampled at `n_heights`
    heights from min_height_m to max_height_m.
    """

    n_offsets: PositiveInt
    half_width_m: NonNegativeFloat
    n_heights: PositiveInt
    min_height_m: NonNegativeFloat
    max_height_m: NonNegativeFloat

    @model_validator(mode="after")
    def _check_grid(self) -> Self:
        if self.min_height_m > self.max_height_m:
            raise ValueError("min_height_m must not exceed max_height_m")
        if self.n_offsets > 1 and self.half_width_m == 0:
            raise ValueError("n_offsets > 1 needs half_width_m > 0, or the points coincide")
        if self.n_heights > 1 and self.min_height_m == self.max_height_m:
            raise ValueError("n_heights > 1 needs min_height_m < max_height_m")
        return self

    @property
    def n_points(self) -> int:
        """Number of contact-zone sample points: N in the definition of V(t)."""
        return self.n_offsets * self.n_heights


class WindowConfig(_Section):
    """The scoring window, which ends at the contact frame t0."""

    seconds: PositiveFloat


class DistanceBand(_Section):
    """A distance band for Q, covering [previous band's upper_m, upper_m)."""

    label: Annotated[str, Field(min_length=1)]
    upper_m: PositiveFloat | None
    weight: Annotated[float, Field(gt=0, le=1)]


class ScoringConfig(_Section):
    """Incident scoring: the sighted threshold and the distance bands behind Q."""

    sighted_threshold: Share
    bands: Annotated[tuple[DistanceBand, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _check_bands(self) -> Self:
        *closed, last = self.bands
        if last.upper_m is not None:
            raise ValueError("the last distance band must be open-ended (upper_m: null)")
        edges: list[float] = []
        for band in closed:
            if band.upper_m is None:
                raise ValueError(f"only the last distance band may be open-ended: {band.label}")
            edges.append(band.upper_m)
        if any(hi <= lo for lo, hi in itertools.pairwise(edges)):
            raise ValueError("distance band upper_m values must strictly increase")
        labels = [band.label for band in self.bands]
        if len(set(labels)) != len(labels):
            raise ValueError("distance band labels must be unique")
        return self


class UncertaintyConfig(_Section):
    """Position jitter that puts a percentile range on mean visibility.

    Every tracked position is jittered with Gaussian noise of `jitter_sigma_m` per axis,
    independently in each of `n_draws` draws. `seed` seeds the draws, so the same data
    and config always give the same range.
    """

    jitter_sigma_m: NonNegativeFloat
    n_draws: PositiveInt
    low_percentile: Percentile
    high_percentile: Percentile
    seed: NonNegativeInt

    @model_validator(mode="after")
    def _check_percentiles(self) -> Self:
        if self.low_percentile >= self.high_percentile:
            raise ValueError("low_percentile must be below high_percentile")
        return self


class LowConfidenceConfig(_Section):
    """Limits beyond which an incident is flagged low-confidence."""

    max_missing_or_interpolated_share: Share
    max_jitter_range: Share


class ProximityConfig(_Section):
    """The proximity source: opponents close together and closing fast."""

    radius_m: PositiveFloat
    closing_speed_mps: NonNegativeFloat
    ball_in_play_only: bool


class HandballConfig(_Section):
    """Handballs: player A against the ball, with contact where the ball passes A.

    The ball counts only in play and at least `min_ball_height_m` up. A handball play went
    on after is searched up to `search_after_s` after its logged time.
    """

    search_after_s: NonNegativeFloat
    min_ball_height_m: NonNegativeFloat


class RankingConfig(_Section):
    """How the tagging queue mixes sources, matches and pitch zones.

    The pitch is split into `zones_along_length` x `zones_across_width` equal zones;
    `seed` shuffles candidates within each source, match and zone.
    """

    zones_along_length: PositiveInt
    zones_across_width: PositiveInt
    seed: NonNegativeInt


class CandidatesConfig(_Section):
    """Candidates for tagging: their sources, contact frames and de-duplication.

    Every `_s` value is a span of time in seconds, turned into frames at `tracking.fps`.
    """

    tackle_search_before_s: NonNegativeFloat
    tackle_search_after_s: NonNegativeFloat
    foul_search_before_s: NonNegativeFloat
    whistle_max_before_s: NonNegativeFloat
    whistle_max_after_s: NonNegativeFloat
    foul_tackle_link_s: NonNegativeFloat
    free_kick_link_before_s: NonNegativeFloat
    dedup_s: NonNegativeFloat
    handball: HandballConfig
    proximity: ProximityConfig
    ranking: RankingConfig


class TaggerConfig(_Section):
    """The M4 web tagger: how much tracking it replays around a candidate's contact frame."""

    before_s: NonNegativeFloat
    after_s: NonNegativeFloat


class Config(_Section):
    """The whole of config/default.yaml."""

    datasets: DatasetsConfig
    tracking: TrackingConfig
    pitch: PitchConfig
    body: BodyConfig
    official: OfficialConfig
    contact: ContactConfig
    window: WindowConfig
    scoring: ScoringConfig
    uncertainty: UncertaintyConfig
    low_confidence: LowConfidenceConfig
    candidates: CandidatesConfig
    tagger: TaggerConfig

    @model_validator(mode="after")
    def _check_window_frames(self) -> Self:
        frames = self.window.seconds * self.tracking.fps
        if not math.isclose(frames, round(frames), abs_tol=1e-9):
            raise ValueError(
                f"window.seconds * tracking.fps = {frames:g}, not a whole number of frames"
            )
        return self

    @property
    def window_frames(self) -> int:
        """Number of frames in the scoring window."""
        return round(self.window.seconds * self.tracking.fps)

    def frames(self, seconds: float) -> int:
        """A span of time as a whole number of frames, to the nearest frame."""
        return round(seconds * self.tracking.fps)


def config_hash(cfg: Config) -> str:
    """SHA-256 of the validated config, so stored outputs record exactly what made them."""
    return hashlib.sha256(cfg.model_dump_json().encode("utf-8")).hexdigest()


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Read a YAML config file and validate it. Defaults to config/default.yaml."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw: Any = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must hold a YAML mapping, not {type(raw).__name__}")
    return Config.model_validate(raw)
