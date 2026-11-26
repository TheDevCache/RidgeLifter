"""The data a network evaluation works on (the design notes: split out of network.py)."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


EXT_CAP_M = 160.0  # a bank cut into a hillside is carried on at its bank slope for at most this far


@dataclass
class NetData:
    kind: str
    X: np.ndarray
    Y: np.ndarray
    link: np.ndarray  # link index of each sample
    along: np.ndarray  # metres along its link
    bed: np.ndarray  # river/canyon: the channel's deepest line (water - depth); path: the road surface height
    T: np.ndarray  # terrain height at the sample (the ground below this layer)
    hw: np.ndarray  # effective half width (metres)
    dch: np.ndarray  # channel depth below the waterline (metres)
    bank: np.ndarray  # path: shoulder width; river: the larger of the two bank widths (reach only)
    prof: np.ndarray  # channel shape code (SEC.CHANNEL_SHAPES)
    valley_depth: np.ndarray
    valley_hw: np.ndarray
    valley_wall: np.ndarray
    params: dict = field(default_factory=dict)
    links: list = field(default_factory=list)  # [(a_id, b_id, first_sample, last_sample)]
    waterfalls: list = field(default_factory=list)
    pools: list = field(default_factory=list)
    forced: list = field(default_factory=list)
    mouths: list = field(default_factory=list)
    node_water: dict = field(default_factory=dict)  # node id -> its water surface
    steps: list = field(default_factory=list)  #: designed waterfalls: {node, link, a0, a1, drop_m, pool_r, pool_depth, lip_r, lip_depth}
    water: np.ndarray = field(default_factory=lambda: np.zeros(0))  # river/canyon: the graded water surface (5.3.1f 3.3); the bed is water - dch
    sec: dict = field(default_factory=dict)  # river/canyon: the cross-section settings per sample, left and right (see network.build)
    tx: np.ndarray = field(default_factory=lambda: np.zeros(0))  # unit tangent of the centreline at each sample
    ty: np.ndarray = field(default_factory=lambda: np.zeros(0))
    width_set: np.ndarray = field(default_factory=lambda: np.zeros(0))  # the full width as set on the nodes (hw is at least 0.75 pixel, so a narrow road is drawn wider than it is)
    bend: np.ndarray = field(default_factory=lambda: np.zeros(0))  # signed bend: + turning left, - right, -1..1 (1 = a tight bend)

    @property
    def n(self) -> int:
        return len(self.X)

    def reach_m(self) -> float:
        """How far from the centreline this network can change the ground (metres)."""
        if not self.n:
            return 0.0
        if self.kind == "path":
            return float((self.hw + self.bank).max())
        r = self.hw + self.sec["reach"]
        if self.kind == "canyon":
            r = np.maximum(r, self.valley_hw + self.valley_wall + EXT_CAP_M)
        return float(r.max())


