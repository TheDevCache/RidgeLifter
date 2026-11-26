# core/settings.py: copied from ridgelifter/config.py in v6.2 R1 (5.3d section 4); unchanged apart from the import lines. The v2 original is deleted in R7.
"""Configuration data model for the island generator.

Nested dataclasses, one per pipeline stage, plus a RootConfig that holds
them all. Every stage config exposes stage_hash() — a stable hash of its
own fields, used by pipeline.py to key the stage cache. Field metadata
(min/max/step) is consumed later by the GUI's auto-generated parameter
panel; it has no effect here beyond
documentation, so it's safe to add before the GUI exists.

Units and conventions (fixed, see the design notes):
  - All heights in metres, float32. Converted to 16-bit only at export.
  - Arrays are [y, x], origin top-left (image convention).
  - Sea level is 0.0 m. Land positive, seabed negative.
  - Angles in radians internally; config/UI use degrees.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import tomlkit


def _stable_repr(value: Any) -> str:
    """Canonical string repr for hashing. Sorted, so dict/field order never matters."""
    if dataclasses.is_dataclass(value):
        items = sorted(dataclasses.asdict(value).items())
        return "{" + ",".join(f"{k}={_stable_repr(v)}" for k, v in items) + "}"
    if isinstance(value, dict):
        items = sorted(value.items())
        return "{" + ",".join(f"{k}={_stable_repr(v)}" for k, v in items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_stable_repr(v) for v in value) + "]"
    if isinstance(value, float):
        # Fixed precision so float repr differences don't create spurious
        # cache misses, while still distinguishing genuinely different values.
        return f"{value:.10g}"
    return repr(value)


def stage_hash(cfg: Any) -> str:
    """Stable sha256 hex digest of a stage config's fields.

    Do NOT use Python's built-in hash() — it is randomised per process
    (PYTHONHASHSEED) and would break cache persistence and reproducibility
    across runs.
    """
    return hashlib.sha256(_stable_repr(cfg).encode("utf-8")).hexdigest()


def _meta(min_: float | None = None, max_: float | None = None, step: float | None = None, **extra: Any) -> dict:
    """Shorthand for dataclasses.field(metadata=...) building, used by every
    tunable field below so the GUI can later introspect ranges."""
    m: dict[str, Any] = {}
    if min_ is not None:
        m["min"] = min_
    if max_ is not None:
        m["max"] = max_
    if step is not None:
        m["step"] = step
    m.update(extra)
    return m


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------


@dataclass
class WorldConfig:
    resolution: int = field(default=4033, metadata=_meta(513, 8193, 1))
    metres_per_pixel: float = field(default=3.0, metadata=_meta(0.5, 20.0, 0.1))
    sea_level: float = field(default=0.0, metadata=_meta(-500.0, 500.0, 1.0))
    sea: bool = True  # v7.1 B1: false = a world with no sea (land everywhere, no coast mask)
    max_elevation: float = field(default=1200.0, metadata=_meta(50.0, 4000.0, 10.0))
    # Shared: read by both the dune orientation (small_features) and,
    # later, the wind field outside this tool. Do not duplicate this value
    # into any other config section.
    prevailing_wind_deg: float = field(default=270.0, metadata=_meta(0.0, 360.0, 1.0))

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# Stage 1: island mask
# ---------------------------------------------------------------------------


@dataclass
class IslandMaskConfig:
    # 5g/5h originally specified 0.40 "of grid half-width" with a target
    # land fraction of ~0.3-0.5 at defaults. Those two don't agree: land
    # is thresholded at `radius_fraction` in a space spanning [-1,1] per
    # axis (i.e. normalised by *half*-width), so land_fraction ≈ pi*r^2/4.
    # At r=0.40 that's ~0.126, not 0.3-0.5. Corrected to 0.70, which gives
    # ~0.385 (mid-band) — verified empirically, see
    # the design notes.
    radius_fraction: float = field(default=0.70, metadata=_meta(0.1, 0.9, 0.01))
    warp_amplitude: float = field(default=0.18, metadata=_meta(0.0, 0.6, 0.01))
    warp_frequency: float = field(default=2.5, metadata=_meta(0.5, 10.0, 0.1))
    warp_octaves: int = field(default=4, metadata=_meta(1, 8, 1))
    base_elevation: float = field(default=120.0, metadata=_meta(0.0, 1000.0, 5.0))

    # Outline mode (5g, 2026-10-01): the coastline drawn from control
    # points instead of a warped radial blob. "radial" is the original
    # behaviour and the default, so existing configs are unaffected.
    mode: str = field(default="radial", metadata=_meta(choices=["radial", "outline"]))
    # Normalised 0..1 (x east, y south) control points, clockwise, >= 6.
    outline: list[tuple[float, float]] = field(default_factory=list)
    outline_roughness_m: float = field(default=120.0, metadata=_meta(0.0, 1000.0, 5.0))
    outline_wavelength_m: float = field(default=600.0, metadata=_meta(50.0, 5000.0, 10.0))
    # the design notes: distance over which outline-mode land climbs from sea level to
    # base_elevation (spec default 1200 m). Set 0 for the old automatic rule
    # (30% of the island's inscribed radius), which scales with island size.
    shore_ramp_m: float = field(default=1200.0, metadata=_meta(0.0, 6000.0, 10.0))

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# Stage 2: structure (feature primitives)
# ---------------------------------------------------------------------------


@dataclass
class FeatureSpec:
    kind: str = "ridge"  # "ridge" | "saddle" | "cliff" | "basin" | "dome"
    points: list[tuple[float, float]] = field(default_factory=list)  # normalised 0..1 grid coords
    width: float = 500.0  # metres
    height: float = 300.0  # metres, signed (basins negative)
    falloff: float = 2.0  # profile exponent; 1=linear, 2=smooth, >3=sharp crest
    params: dict = field(default_factory=dict)
    # the design notes (2026-10-02): features are addressed by NAME, not position.
    # Legacy configs without names get "<kind>_<index>" on load (ensure_names).
    name: str = ""
    group: str = ""
    enabled: bool = True
    # the design notes: spline kinds (ridge/saddle/basin/cliff) fitted as a periodic
    # spline: a ring with no end caps. `plateau` is always a closed polygon.
    closed: bool = False

    def stage_hash(self) -> str:
        return stage_hash(self)


# Feature kinds. `plateau` (R3) and `river` (R5) are new; the rest are 5g's.
FEATURE_KINDS = ("ridge", "saddle", "cliff", "basin", "dome", "plateau", "river")


@dataclass
class GroupSpec:
    """the design notes: a named set of features that can be switched off or lifted
    together. height_offset_m is added to each member's height AFTER its
    own height_scale is applied: eff = height * height_scale + offset."""

    name: str = ""
    enabled: bool = True
    height_offset_m: float = field(default=0.0, metadata=_meta(-2000.0, 2000.0, 5.0))
    height_scale: float = field(default=1.0, metadata=_meta(0.0, 5.0, 0.05))

    def stage_hash(self) -> str:
        return stage_hash(self)


@dataclass
class StructureConfig:
    features: list[FeatureSpec] = field(default_factory=list)
    # Stored here (so edits invalidate the structure stage onward through the
    # normal cache key) but written to TOML as the root-level [[groups]] table.
    groups: list[GroupSpec] = field(default_factory=list)

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# Stage 2b (5g "5a"): coast segments — per-stretch coast types, sea cliffs
# ---------------------------------------------------------------------------

COAST_TYPES = ("beach", "cliff_plunge", "cliff_beach", "rocky")

# Per-type parameter defaults (5g, Stage 5 table). A CoastSegment's own
# `params` override these key by key; keys not listed here are ignored.
COAST_TYPE_DEFAULTS: dict[str, dict[str, float]] = {
    "beach": {"beach_width_m": 60.0, "shelf_width_m": 300.0, "shelf_gradient": 0.05},
    "cliff_plunge": {
        "height": 150.0, "face_width_m": 9.0, "plateau_width_m": 400.0,
        "foot_depth_m": 20.0, "offshore_depth_m": 50.0, "offshore_width_m": 800.0,
    },
    "cliff_beach": {
        "height": 150.0, "face_width_m": 9.0, "plateau_width_m": 400.0,
        "beach_width_m": 40.0, "beach_height_m": 1.5,
        "shelf_width_m": 300.0, "shelf_gradient": 0.05,
    },
    # 5g gives only height/face_width/plateau for `rocky`; the seabed
    # parameters below are this implementation's own choice (a shallow
    # shelf), recorded in 5.3a (section 6).
    "rocky": {
        "height": 50.0, "face_width_m": 25.0, "plateau_width_m": 300.0,
        "foot_depth_m": 5.0, "offshore_depth_m": 30.0, "offshore_width_m": 500.0,
    },
}


@dataclass
class CoastSegment:
    type: str = "cliff_plunge"
    # Normalised 0..1, snapped to the nearest coast point; the segment is
    # the SHORTER arc between them. TOML keys are `from` / `to` (Python
    # keywords/awkward names, hence the alias metadata).
    from_xy: tuple[float, float] = field(default=(0.0, 0.0), metadata={"toml": "from"})
    to_xy: tuple[float, float] = field(default=(0.0, 0.0), metadata={"toml": "to"})
    params: dict = field(default_factory=dict)
    name: str = ""  # the design notes: same naming rule as features

    def stage_hash(self) -> str:
        return stage_hash(self)


@dataclass
class CoastConfig:
    default_type: str = field(default="beach", metadata=_meta(choices=list(COAST_TYPES)))
    transition_m: float = field(default=250.0, metadata=_meta(0.0, 2000.0, 10.0))
    # 5.3b TEMP 1: true = the blend between coast types happens OUTSIDE each
    # segment (it claims transition_m of default coast past both ends), so a
    # segment is fully its type from `from` to `to` even when short. false =
    # the old centred blend (half of it inside the segment).
    blend_outside_segments: bool = True
    segments: list[CoastSegment] = field(default_factory=list)

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# Stage 3: noise dressing
# ---------------------------------------------------------------------------


@dataclass
class NoiseConfig:
    base_amplitude: float = field(default=15.0, metadata=_meta(0.0, 200.0, 1.0))
    frequency: float = field(default=6.0, metadata=_meta(0.5, 40.0, 0.1))
    octaves: int = field(default=5, metadata=_meta(1, 8, 1))
    lacunarity: float = field(default=2.0, metadata=_meta(1.5, 3.0, 0.05))
    gain: float = field(default=0.5, metadata=_meta(0.1, 0.9, 0.01))
    warp_amplitude: float = field(default=0.05, metadata=_meta(0.0, 0.5, 0.01))
    # Amplitude is reduced near structural feature crests so noise doesn't
    # destroy the placed ridge/cliff/etc. 0 = no reduction, 1 = fully flat.
    crest_reduction: float = field(default=0.7, metadata=_meta(0.0, 1.0, 0.05))
    # Bug fix 2026-10-02 (found from the first live screenshot): with a
    # +-15 m noise amplitude and a base dome that ramps up from 0 at the
    # coast, noise pushed near-shore land BELOW sea level. The lake-fill
    # stage then flooded those cells, leaving a thin lip of land offshore
    # of a "moat". Noise on land now can't lower the surface below sea
    # level: its amplitude is capped by the local height above sea level.
    keep_land_above_sea: bool = True

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# Stage 4: erosion
# ---------------------------------------------------------------------------


@dataclass
class ErosionConfig:
    enabled: bool = True
    droplets: int = field(default=2_000_000, metadata=_meta(0, 20_000_000, 100_000))
    max_steps: int = field(default=64, metadata=_meta(8, 256, 1))
    inertia: float = field(default=0.05, metadata=_meta(0.0, 0.9, 0.01))
    # 5h originally specified 4.0. At that value, capacity = -dh * speed *
    # water * capacity_factor comes out ~10-14x larger than the actual
    # per-step height drop (-dh) once a droplet's speed builds up on this
    # terrain's typical slopes — which means erosion is essentially never
    # capacity-limited: `erode_rate` stops mattering and a droplet erodes
    # close to the full -dh at every downhill step for its whole run.
    # Measured effect on a representative test config (a test map, 
    # 2026-09-17): mean net elevation change across the island was -160m
    # for 400k droplets, with isolated single-pixel pits up to -240m deep
    # scattered island-wide — not real drainage, just runaway erosion.
    # Corrected to 0.05, which keeps capacity comparable to typical -dh
    # and (combined with the deposit-on-exit fix in stages/erosion.py)
    # brings total deposited/total eroded to ~93%, with pit depths in the
    # single-digit metres. See the design notes.
    capacity_factor: float = field(default=0.05, metadata=_meta(0.01, 5.0, 0.01))
    min_capacity: float = field(default=0.01, metadata=_meta(0.0, 1.0, 0.001))
    deposit_rate: float = field(default=0.3, metadata=_meta(0.0, 1.0, 0.01))
    erode_rate: float = field(default=0.3, metadata=_meta(0.0, 1.0, 0.01))
    erode_radius: int = field(default=3, metadata=_meta(1, 10, 1))
    gravity: float = field(default=4.0, metadata=_meta(0.1, 20.0, 0.1))
    evaporation: float = field(default=0.02, metadata=_meta(0.0, 0.5, 0.005))
    thermal_passes: int = field(default=0, metadata=_meta(0, 20, 1))
    talus_angle_deg: float = field(default=33.0, metadata=_meta(10.0, 60.0, 1.0))
    # Optimisation fallback (5g/5h): run erosion at resolution * scale, then
    # upsample the delta rather than the eroded terrain. Not the default —
    # only set below 1.0 if full-resolution erosion proves too slow.
    resolution_scale: float = field(default=1.0, metadata=_meta(0.1, 1.0, 0.05))
    # the design notes (2026-10-02): the droplet model is per-cell, so max_steps and
    # erode_radius are defined for the 3 m/px reference grid (4033) and are
    # scaled by 3 / metres_per_pixel at any other resolution (a 12 m preview
    # droplet takes 16 steps of 12 m = the same 192 m path). Deposition is
    # also bounded: a cell may not end up more than clamp_allowance_m above
    # the highest, or below the lowest, ORIGINAL height within clamp_window_m.
    # Without the bound, a droplet that ends at the coast dumps its whole
    # sediment load on one pixel (pre 94 m -> 1129 m at 1009, 1742 m at
    # 2017): the preview/export peak mismatch in the 2026-10-02 trial.
    clamp_to_neighbourhood: bool = True
    clamp_window_m: float = field(default=30.0, metadata=_meta(6.0, 200.0, 1.0))
    clamp_allowance_m: float = field(default=5.0, metadata=_meta(0.0, 50.0, 0.5))
    # 5.3b TEMP 18: droplets carving gullies on both sides of a cell leave
    # one-cell needles (and one-cell pits that the lake fill turns into
    # puddles). After erosion, a cell that rises above ALL 8 neighbours (or
    # sinks below all of them) by more than tan(despike_slope_deg) x cell size
    # is pulled back to that limit. Only cells erosion changed are touched;
    # protected cells (cliffs, rivers) never. 0 disables.
    despike_slope_deg: float = field(default=50.0, metadata=_meta(0.0, 85.0, 1.0))
    # v7 D3: the heightmap as the game engine draws it, applied to the whole finished ground after erosion. cliff_cap_deg: no step between
    # neighbouring pixels steeper than this (cells that break the cap are cut back or filled in; 0 disables). spike_fix_m: a one-pixel spike or notch taller
    # than this above/below both neighbours along an axis is pulled back to the neighbour (0 disables).
    cliff_cap_deg: float = field(default=72.0, metadata=_meta(0.0, 89.0, 1.0))
    spike_fix_m: float = field(default=5.0, metadata=_meta(0.0, 100.0, 0.5))
    # v7 E9 (optional look, off by default): strata_step_m > 0 cuts benches at that height step across the whole land; strata_strength blends it with the ground
    # (0..1) and strata_sharpness is the share of each band that is the steep riser instead of the flat bench (0 = all bench, 1 = all slope).
    strata_step_m: float = field(default=0.0, metadata=_meta(0.0, 500.0, 1.0))
    strata_strength: float = field(default=1.0, metadata=_meta(0.0, 1.0, 0.05))
    strata_sharpness: float = field(default=0.6, metadata=_meta(0.0, 1.0, 0.05))

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# Stage 5: coastal shaping
# ---------------------------------------------------------------------------


@dataclass
class CoastalConfig:
    beach_width: float = field(default=60.0, metadata=_meta(0.0, 500.0, 5.0))
    cliff_steepen: float = field(default=1.5, metadata=_meta(1.0, 5.0, 0.1))
    shelf_width: float = field(default=300.0, metadata=_meta(0.0, 2000.0, 10.0))
    shelf_gradient: float = field(default=0.05, metadata=_meta(0.001, 0.5, 0.001))

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# Stage 6: water (rivers and lakes) — optional, cuttable per 5g
# ---------------------------------------------------------------------------


@dataclass
class WaterConfig:
    enabled: bool = True
    min_lake_depth: float = field(default=2.0, metadata=_meta(0.0, 50.0, 0.5))
    min_lake_area: float = field(default=2000.0, metadata=_meta(0.0, 1_000_000.0, 100.0))
    # Risk mitigation (5g/5h): priority-flood can flatten large areas
    # unexpectedly on a noisy heightfield. Cap how much fill a single
    # depression is allowed before it's skipped rather than filled.
    max_fill_depth: float = field(default=30.0, metadata=_meta(1.0, 200.0, 1.0))
    river_threshold: float = field(default=500.0, metadata=_meta(1.0, 100_000.0, 10.0))
    river_base_width: float = field(default=4.0, metadata=_meta(0.5, 50.0, 0.5))

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# Stage 7: small features (hills + dunes)
# ---------------------------------------------------------------------------


@dataclass
class SmallFeaturesConfig:
    hills_enabled: bool = True
    hill_density: float = field(default=1.0, metadata=_meta(0.0, 5.0, 0.1))
    hill_min_radius: float = field(default=20.0, metadata=_meta(1.0, 500.0, 1.0))
    hill_max_radius: float = field(default=120.0, metadata=_meta(1.0, 1000.0, 1.0))
    hill_min_height: float = field(default=2.0, metadata=_meta(0.0, 200.0, 0.5))
    hill_max_height: float = field(default=15.0, metadata=_meta(0.0, 400.0, 0.5))

    dunes_enabled: bool = True
    # Bug fix 2026-10-02: dunes used to cover everything low, gentle and
    # within 1500 m of water — on the default island that was the whole
    # vegetated rim, which read as horizontal scanlines and made ~60% of
    # land "sand" in the surface map. Now: a 600 m coastal band, and a
    # placement threshold so only the strongest sand conditions get dunes.
    dune_coast_range_m: float = field(default=600.0, metadata=_meta(50.0, 3000.0, 10.0))
    dune_min_placement: float = field(default=0.25, metadata=_meta(0.0, 0.9, 0.01))
    # 5.3b TEMP 8: true = dunes only inside [[regions]] that set dune_density
    # (e.g. just the east "Dune Shelf"), instead of along every beach coast.
    dunes_in_regions_only: bool = False
    dune_wavelength: float = field(default=80.0, metadata=_meta(5.0, 1000.0, 1.0))
    dune_height: float = field(default=6.0, metadata=_meta(0.0, 100.0, 0.5))
    # 0.75 -> shallow windward rise over 75% of wavelength, steep slip face
    # over the remaining 25% (~3:1 asymmetry). prevailing_wind_deg is read
    # from WorldConfig, never duplicated here — see WorldConfig docstring.
    windward_fraction: float = field(default=0.75, metadata=_meta(0.5, 0.95, 0.01))
    crest_wander: float = field(default=0.15, metadata=_meta(0.0, 1.0, 0.01))
    wander_frequency: float = field(default=3.0, metadata=_meta(0.5, 20.0, 0.1))

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# Stage 8: mask derivation
# ---------------------------------------------------------------------------


@dataclass
class SurfaceConfig:
    """Thresholds for the rule-based surface map (5g Stage 8, 2026-10-01).
    Priority, highest first: water, rock, sand, forest, grass."""

    rock_slope_deg: float = field(default=38.0, metadata=_meta(10.0, 89.0, 1.0))
    rock_height_m: float = field(default=760.0, metadata=_meta(0.0, 4000.0, 10.0))
    sand_below_m: float = field(default=6.0, metadata=_meta(0.0, 100.0, 0.5))
    # "Land below sand_below_m on beach coasts": only counts within this
    # distance of water (sea or lake); inland lowlands are grass.
    sand_coast_range_m: float = field(default=400.0, metadata=_meta(0.0, 5000.0, 10.0))
    forest_slope_min_deg: float = field(default=8.0, metadata=_meta(0.0, 89.0, 1.0))
    forest_slope_max_deg: float = field(default=38.0, metadata=_meta(0.0, 89.0, 1.0))
    forest_height_min_m: float = field(default=230.0, metadata=_meta(0.0, 4000.0, 10.0))
    forest_height_max_m: float = field(default=650.0, metadata=_meta(0.0, 4000.0, 10.0))
    # Aspect window (compass degrees, clockwise from N) that counts as
    # facing N or E; 300 -> 160 runs through north.
    forest_aspect_from_deg: float = field(default=300.0, metadata=_meta(0.0, 360.0, 1.0))
    forest_aspect_to_deg: float = field(default=160.0, metadata=_meta(0.0, 360.0, 1.0))
    # Normalised (log-scaled) flow accumulation above which valley floors
    # count as forest regardless of slope/height/aspect.
    forest_flow_threshold: float = field(default=0.75, metadata=_meta(0.0, 1.0, 0.01))
    # mask_cliff: slope above this inside a cliff segment's face band.
    cliff_slope_deg: float = field(default=60.0, metadata=_meta(10.0, 89.0, 1.0))

    def stage_hash(self) -> str:
        return stage_hash(self)


@dataclass
class MaskConfig:
    slope_max_deg: float = field(default=60.0, metadata=_meta(10.0, 89.0, 1.0))
    coast_mask_range: float = field(default=1000.0, metadata=_meta(10.0, 5000.0, 10.0))
    surface: SurfaceConfig = field(default_factory=SurfaceConfig)

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# the design notes: region masks; R7: diagnostics
# ---------------------------------------------------------------------------

# Surface ids. 0-4 are 5g (2026-10-01); 5-6 are R6 (2026-10-02).
SURFACE_NAMES = {0: "water", 1: "sand", 2: "grass", 3: "forest", 4: "rock", 5: "desert", 6: "snow"}
SURFACE_BY_NAME = {v: k for k, v in SURFACE_NAMES.items()}


@dataclass
class RegionSpec:
    """A named area (polygon or painted PNG) that sets the surface type and
    optionally the local terrain character. Precedence for the surface map:
    water > region surface > rule-based."""

    name: str = ""
    polygon: list[tuple[float, float]] = field(default_factory=list)  # normalised, closed implicitly
    mask_png: str = ""  # 8-bit PNG under configs/regions/, any resolution (resampled)
    feather_m: float = field(default=100.0, metadata=_meta(0.0, 2000.0, 10.0))
    surface: str = ""  # "" = no override, else one of SURFACE_BY_NAME (not "water")
    noise_scale: float = field(default=1.0, metadata=_meta(0.0, 5.0, 0.05))
    erosion_scale: float = field(default=1.0, metadata=_meta(0.0, 5.0, 0.05))
    hill_density: float = field(default=1.0, metadata=_meta(0.0, 5.0, 0.05))
    height_offset_m: float = field(default=0.0, metadata=_meta(-1000.0, 1000.0, 5.0))
    # Dune fields inside the region (5.3b TEMP 8): -1 = not set (the region
    # leaves dunes alone); 0 = none; 1 = normal; >1 denser. With
    # small.dunes_in_regions_only = true, dunes appear ONLY where a region sets it.
    dune_density: float = field(default=-1.0, metadata=_meta(-1.0, 5.0, 0.05))

    def stage_hash(self) -> str:
        return stage_hash(self)


@dataclass
class DiagnosticsConfig:
    """the design notes: thresholds for the post-generate warnings (stage `diagnostics`)."""

    enabled: bool = True
    trapped_lake_range_m: float = field(default=500.0, metadata=_meta(50.0, 5000.0, 10.0))
    inland_sea_min_km2: float = field(default=0.1, metadata=_meta(0.0, 10.0, 0.01))
    feature_offland_fraction: float = field(default=0.5, metadata=_meta(0.1, 1.0, 0.05))
    min_feature_cells: float = field(default=3.0, metadata=_meta(1.0, 20.0, 0.5))

    def stage_hash(self) -> str:
        return stage_hash(self)


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------


@dataclass
class RootConfig:
    seed: int = 0
    world: WorldConfig = field(default_factory=WorldConfig)
    island: IslandMaskConfig = field(default_factory=IslandMaskConfig)
    structure: StructureConfig = field(default_factory=StructureConfig)
    coast: CoastConfig = field(default_factory=CoastConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    erosion: ErosionConfig = field(default_factory=ErosionConfig)
    coastal: CoastalConfig = field(default_factory=CoastalConfig)
    water: WaterConfig = field(default_factory=WaterConfig)
    small: SmallFeaturesConfig = field(default_factory=SmallFeaturesConfig)
    masks: MaskConfig = field(default_factory=MaskConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    # the design notes. Root-level [[regions]]. They touch structure (height offset),
    # noise, erosion, small features and the surface mask, so pipeline.py
    # mixes their hash into every cache key from the structure stage on.
    regions: list[RegionSpec] = field(default_factory=list)


# Stage configs in pipeline order, paired with the RootConfig attribute name
# that holds them. pipeline.py imports this to build cache keys generically
# rather than hardcoding nine attribute lookups.
STAGE_CONFIG_ORDER: list[str] = [
    "island",
    "structure",
    "coast",
    "noise",
    "erosion",
    "coastal",
    "water",
    "small",
    "masks",
    "diagnostics",
]


# ---------------------------------------------------------------------------
# TOML load/save
# ---------------------------------------------------------------------------


def _dataclass_to_plain(value: Any) -> Any:
    """Recursively convert dataclasses/tuples to plain dict/list for tomlkit."""
    if dataclasses.is_dataclass(value):
        return {
            (f.metadata.get("toml") or f.name): _dataclass_to_plain(getattr(value, f.name))
            for f in fields(value)
        }
    if isinstance(value, (list, tuple)):
        return [_dataclass_to_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _dataclass_to_plain(v) for k, v in value.items()}
    return value


def _merge_into_dataclass(cls: type, data: dict) -> Any:
    """Build a dataclass instance from a (possibly partial) dict, recursing
    into nested dataclass fields so a partial TOML file still loads with
    defaults for anything missing."""
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        key = f.metadata.get("toml") or f.name  # e.g. CoastSegment.from_xy <- "from"
        if key not in data and f.name in data:
            key = f.name
        if key not in data:
            continue
        raw = data[key]
        f_type = f.type
        # Resolve string annotations (from `from __future__ import annotations`).
        if isinstance(f_type, str):
            f_type = globals().get(f_type, f_type)

        if f.name == "features" and cls is StructureConfig:
            kwargs[f.name] = [_merge_into_dataclass(FeatureSpec, d) for d in raw]
        elif f.name == "groups" and cls is StructureConfig:
            kwargs[f.name] = [_merge_into_dataclass(GroupSpec, d) for d in raw]
        elif f.name == "regions" and cls is RootConfig:
            kwargs[f.name] = [_merge_into_dataclass(RegionSpec, d) for d in raw]
        elif dataclasses.is_dataclass(f_type) and isinstance(raw, dict):
            kwargs[f.name] = _merge_into_dataclass(f_type, raw)
        elif f.name == "segments" and cls is CoastConfig:
            kwargs[f.name] = [_merge_into_dataclass(CoastSegment, d) for d in raw]
        elif f.name in ("points", "outline", "polygon"):
            kwargs[f.name] = [tuple(p) for p in raw]
        elif cls is CoastSegment and f.name in ("from_xy", "to_xy"):
            kwargs[f.name] = tuple(raw)
        elif isinstance(raw, dict):
            kwargs[f.name] = dict(raw)
        else:
            kwargs[f.name] = raw
    return cls(**kwargs)


def _unwrap(v):
    """tomlkit items -> plain python (so dict(...) copies are really plain)."""
    if isinstance(v, dict):
        return {k: _unwrap(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_unwrap(x) for x in v]
    if hasattr(v, "unwrap"):
        return v.unwrap()
    return v


def config_to_plain(cfg: RootConfig) -> dict:
    """Plain-dict form of a RootConfig as it is written to TOML: structure
    groups are lifted to the root-level [[groups]] table."""
    plain = _dataclass_to_plain(cfg)
    groups = plain.get("structure", {}).pop("groups", [])
    if groups:
        plain["groups"] = groups
    if not plain.get("regions"):
        plain.pop("regions", None)
    return plain


def config_from_plain(data: dict) -> RootConfig:
    """Inverse of config_to_plain (also accepts a legacy dict without groups)."""
    data = dict(data)
    groups = data.pop("groups", None)
    cfg = _merge_into_dataclass(RootConfig, data)
    if groups is not None:
        cfg.structure.groups = [_merge_into_dataclass(GroupSpec, dict(g)) for g in groups]
    ensure_names(cfg)
    return cfg


def ensure_names(cfg: RootConfig) -> RootConfig:
    """the design notes: give unnamed features / coast segments / regions an automatic
    name "<kind>_<index>" (index = position in the list), skipping any name
    already taken. Explicit duplicate names are an error. Idempotent."""
    for label, items, kindattr in (
        ("feature", cfg.structure.features, "kind"),
        ("coast segment", cfg.coast.segments, "type"),
        ("region", cfg.regions, None),
    ):
        explicit = [it.name for it in items if it.name]
        dupes = sorted({n for n in explicit if explicit.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate {label} names: {dupes}")
        taken = set(explicit)
        for i, it in enumerate(items):
            if not it.name:
                base = f"{getattr(it, kindattr)}_{i}" if kindattr else f"region_{i}"
                name, n = base, 1
                while name in taken:
                    n += 1
                    name = f"{base}_{n}"
                it.name = name
                taken.add(name)
    gnames = [g.name for g in cfg.structure.groups]
    if len(set(gnames)) != len(gnames) or "" in gnames:
        raise ValueError(f"group names must be unique and non-empty: {gnames}")
    return cfg


def validate_names(cfg: RootConfig) -> None:
    """Non-mutating subset of ensure_names, run by the pipeline: duplicate
    explicit names, and features naming a group that does not exist."""
    for label, items in (("feature", cfg.structure.features), ("coast segment", cfg.coast.segments), ("region", cfg.regions)):
        names = [it.name for it in items if it.name]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate {label} names: {dupes}")
    known = {g.name for g in cfg.structure.groups}
    for f in cfg.structure.features:
        if f.group and f.group not in known:
            raise ValueError(f"feature {f.name or f.kind!r} belongs to unknown group {f.group!r}")


def save_config(cfg: RootConfig, path: str | Path) -> None:
    """Write a RootConfig to a TOML file via tomlkit (preserves formatting
    better than tomllib round-trips would if we ever read-modify-write the
    same file interactively from the GUI). Automatic names are written back."""
    ensure_names(cfg)
    doc = tomlkit.document()
    plain = config_to_plain(cfg)
    for key, value in plain.items():
        doc[key] = value
    Path(path).write_text(tomlkit.dumps(doc), encoding="utf-8")


def load_config(path: str | Path) -> RootConfig:
    """Load a RootConfig from a TOML file. Missing fields fall back to
    dataclass defaults, so a partial/hand-edited file still loads."""
    text = Path(path).read_text(encoding="utf-8")
    data = tomlkit.parse(text)
    return config_from_plain(_unwrap(dict(data)))
