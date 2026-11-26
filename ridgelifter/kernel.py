"""The few types every layer evaluator needs, in a module that imports nothing from ridgelifter (v6.2 R2.1, 5.3d section 5.1).

Evaluators import `LayerResult` from here and never from `compose`, which removes the evaluator <-> compose import cycles. `compose` and `model` re-export the names so older imports keep working.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class ModelError(ValueError):
    """A document edit that would leave the project invalid."""


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def hash_obj(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


@dataclass
class LayerResult:
    layer_id: str
    name: str
    kind: str
    H_after: np.ndarray  # float32 (res, res): the running height after this layer
    shape: Any = None  # a geom.ResolvedShape or None
    crop: tuple[int, int, int, int] | None = None  # world rows r0:r1, cols c0:c1 the arrays below cover
    inside: np.ndarray | None = None
    alpha: np.ndarray | None = None
    target: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    seconds: float = 0.0
    extras: dict = field(default_factory=dict)  # name -> array over `crop` (protect, paint weight, river level, ...)
    data: dict = field(default_factory=dict)  # non-array results for the finishing stage (network samples, hill list, ...)
    inputs: str | None = None  # v7.2 B2: a signature of what the layer read from the layers below other than the running height (set by compose from LayerType.inputs); a carried-over result is only valid while it is unchanged

    def nbytes(self) -> int:
        n = self.H_after.nbytes
        for a in (self.inside, self.alpha, self.target, *self.extras.values()):
            if a is not None:
                n += a.nbytes
        return n


@dataclass
class EvalContext:
    """What an evaluator receives (5.3d section 5.1): the project being evaluated, the layer's index, the running height beneath it, the results of the layers below, the grid
    and the layer's seed. `last_cell` maps each partition id to the index of its last cell zone (the seam pass runs after that one)."""

    project: Any
    k: int
    H_before: Any
    results: list
    grid: Any
    seed: int
    last_cell: dict = field(default_factory=dict)
