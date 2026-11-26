# core/context.py: copied from ridgelifter/context.py in v6.2 R1 (5.3d section 4); imports changed, and ProgressCallback added (it lived in ridgelifter/pipeline.py, which is not copied). The v2 original is deleted in R7.
"""Generation context and the deterministic RNG helper.

See the design notes. GenContext is what every stage takes,
mutates, and returns — simple and debuggable rather than clever.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from core.settings import RootConfig

ProgressCallback = Callable[[str, float], None]  # (stage name, fraction done); was ridgelifter.pipeline.ProgressCallback


@dataclass
class GenContext:
    cfg: RootConfig
    height: np.ndarray  # float32 [y,x], metres — the evolving terrain
    land_mask: np.ndarray  # bool [y,x]
    flow: np.ndarray | None = None  # float32, flow accumulation, set by erosion
    water_mask: np.ndarray | None = None  # bool, sea + lakes + rivers
    sand_mask: np.ndarray | None = None  # float32 0..1, set by small_features
    masks: dict[str, np.ndarray] = field(default_factory=dict)  # stage 8 output
    # Internal float32 layers shared between stages. Keys
    # written by stages/coast_segments.py: "protect" (0..1, keeps noise,
    # erosion and hills off cliff faces and cliff-beach strips),
    # "cliff_weight" (0..1, how strongly a pixel's nearest coast is a
    # non-beach type), "cliff_face" (0..1, the face band, for mask_cliff)
    # and "beach_strip" (0..1, cliff_beach sand bars, for the surface
    # map). Absent entirely when no coast segments are configured.
    layers: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)  # anything a stage records for metadata.json

    def copy(self) -> "GenContext":
        """Deep-enough copy for the pipeline cache: new array objects (so a
        later stage mutating in place can't corrupt a cached earlier state),
        shallow copy of meta/masks dicts (their values are treated as
        immutable once written)."""
        return GenContext(
            cfg=self.cfg,
            height=self.height.copy(),
            land_mask=self.land_mask.copy(),
            flow=None if self.flow is None else self.flow.copy(),
            water_mask=None if self.water_mask is None else self.water_mask.copy(),
            sand_mask=None if self.sand_mask is None else self.sand_mask.copy(),
            masks={k: v.copy() for k, v in self.masks.items()},
            layers={k: v.copy() for k, v in self.layers.items()},
            meta=dict(self.meta),
        )


def stage_rng(seed: int, stage_name: str, index: int = 0) -> np.random.Generator:
    """Deterministic per-stage (and, via `index`, per-chunk) RNG.

    Never call np.random.* directly anywhere in this codebase — every
    random draw must come from here, so that the same (seed, stage config)
    always reproduces the same terrain. `index` is how parallel erosion
    chunks each get an independent, execution-order-independent stream.
    """
    h = hashlib.sha256(f"{seed}:{stage_name}:{index}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def make_empty_context(cfg: RootConfig) -> GenContext:
    """Blank starting context: flat land-free grid, before stage 1 runs."""
    res = cfg.world.resolution
    return GenContext(
        cfg=cfg,
        height=np.zeros((res, res), dtype=np.float32),
        land_mask=np.zeros((res, res), dtype=bool),
    )
