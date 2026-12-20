"""Line monitor: tells apart "the line is making more defects" from "the camera/lighting/model has drifted".

Two different alarms, because they need two different responses:

* reject_rate  - the share of rejected items over the last window exceeds the limit. Defects are real (or the
                 threshold is too tight). Response: look at the process upstream.
* score_drift  - the median score of items that PASSED moved away from its calibration value. Good product does not
                 change, so this is a change of the measuring system: lighting, camera, lens, a new product variant.
                 Response: re-check the camera, re-calibrate.

Passed-item scores are used for drift because a rising defect rate moves the reject tail, not the bulk.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MonitorAlert:
    kind: str            # "reject_rate" | "score_drift"
    item_index: int
    detail: str


class LineMonitor:
    def __init__(self, cal_median: float, cal_std: float, max_reject_rate: float = 0.25, window: int = 100,
                 drift_sigmas: float = 4.0):
        self.cal_median, self.cal_std = cal_median, cal_std
        self.max_reject_rate = max_reject_rate
        self.window = window
        self.drift_sigmas = drift_sigmas
        self._decisions: deque[int] = deque(maxlen=window)
        self._pass_scores: deque[float] = deque(maxlen=window)
        self._n = 0
        self._active: set[str] = set()

    def update(self, score: float, decision: str) -> list[MonitorAlert]:
        self._n += 1
        self._decisions.append(0 if decision == "pass" else 1)
        if decision == "pass" and score == score:
            self._pass_scores.append(score)
        alerts: list[MonitorAlert] = []
        if len(self._decisions) == self.window:
            rate = sum(self._decisions) / self.window
            self._edge(alerts, "reject_rate", rate > self.max_reject_rate,
                       f"reject rate {rate:.0%} over the last {self.window} items (limit {self.max_reject_rate:.0%})")
        if len(self._pass_scores) >= self.window // 2:
            med = float(np.median(self._pass_scores))
            se = 1.25 * self.cal_std / np.sqrt(len(self._pass_scores))
            z = (med - self.cal_median) / se
            self._edge(alerts, "score_drift", abs(z) > self.drift_sigmas,
                       f"median score of passed items {med:.2f} vs calibration {self.cal_median:.2f} ({z:+.1f} sigma)")
        return alerts

    def _edge(self, out: list[MonitorAlert], kind: str, active: bool, detail: str) -> None:
        """Raise once when a condition starts, not on every item while it lasts."""
        if active and kind not in self._active:
            self._active.add(kind)
            out.append(MonitorAlert(kind, self._n, detail))
        elif not active:
            self._active.discard(kind)
