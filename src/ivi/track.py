"""Multi-item tracker for objects moving on a belt.

Constant-velocity prediction plus Hungarian assignment with a distance gate. Belt motion is very regular, so this
is enough: the point is to give every physical product ONE identity across frames, so views can be pooled into one
decision and the reject can be aimed at the right item.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .segment import Detection


@dataclass
class Track:
    id: int
    x: float
    y: float
    vx: float
    vy: float = 0.0
    first_frame: int = 0
    last_frame: int = 0
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    touches_border: bool = False
    history: list[tuple[int, float, float]] = field(default_factory=list)
    last_det: Detection | None = None

    def predict(self, frames: int = 1) -> tuple[float, float]:
        return self.x + self.vx * frames, self.y + self.vy * frames


class Tracker:
    def __init__(self, gate_px: float = 30.0, max_misses: int = 4, min_hits: int = 3, velocity_alpha: float = 0.3,
                 default_vx: float = 6.0):
        self.gate = gate_px
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.alpha = velocity_alpha
        self.default_vx = default_vx
        self.tracks: list[Track] = []
        self._next = 0

    def belt_velocity(self) -> float:
        """Belt speed from established tracks. Tracks cut by the frame edge are left out: the centroid of a
        half-visible product moves slower than the belt and would drag the estimate down."""
        v = [t.vx for t in self.tracks if t.confirmed and t.hits >= 8 and not t.touches_border]
        return float(np.median(v)) if v else self.default_vx

    def update(self, frame: int, dets: list[Detection]) -> tuple[list[Track], list[Track]]:
        """Returns (tracks matched this frame, tracks that just ended)."""
        preds = [t.predict(frame - t.last_frame) for t in self.tracks]
        matches: dict[int, int] = {}
        if self.tracks and dets:
            cost = np.full((len(self.tracks), len(dets)), 1e6)
            for i, (px, py) in enumerate(preds):
                for j, d in enumerate(dets):
                    dist = float(np.hypot(px - d.cx, py - d.cy))
                    if dist <= self.gate:
                        cost[i, j] = dist
            for i, j in zip(*linear_sum_assignment(cost), strict=True):
                if cost[i, j] < 1e6:
                    matches[int(i)] = int(j)

        matched: list[Track] = []
        for i, j in matches.items():
            t, d = self.tracks[i], dets[j]
            dt = max(frame - t.last_frame, 1)
            if not d.touches_border:                      # a clipped product's centroid is biased: keep the velocity
                t.vx += self.alpha * ((d.cx - t.x) / dt - t.vx)
                t.vy += self.alpha * ((d.cy - t.y) / dt - t.vy)
            t.x, t.y, t.last_frame = d.cx, d.cy, frame
            t.hits += 1
            t.misses = 0
            t.touches_border = d.touches_border
            t.last_det = d
            t.history.append((frame, d.cx, d.cy))
            if t.hits >= self.min_hits:
                t.confirmed = True
            matched.append(t)
        for j, d in enumerate(dets):
            if j not in matches.values():
                t = Track(self._next, d.cx, d.cy, self.belt_velocity(), 0.0, frame, frame,
                          touches_border=d.touches_border, history=[(frame, d.cx, d.cy)], last_det=d)
                self._next += 1
                self.tracks.append(t)
                matched.append(t)
        ended: list[Track] = []
        keep: list[Track] = []
        for i, t in enumerate(self.tracks):
            if i not in matches and t.last_frame != frame:
                t.misses += 1
                if t.misses > self.max_misses:
                    ended.append(t)
                    continue
            keep.append(t)
        self.tracks = keep
        return matched, ended
