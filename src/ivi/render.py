"""Draw the line state on a frame: tracks, verdicts, inspection zone and reject gate."""

from __future__ import annotations

import cv2
import numpy as np

from .line import LineRunner

COLOURS = {"pass": (80, 200, 80), "reject": (60, 60, 230), "unverified": (0, 140, 255), None: (0, 220, 230)}


def annotate(frame: np.ndarray, runner: LineRunner, idx: int) -> np.ndarray:
    out = frame.copy()
    z0, z1 = (int(v) for v in runner.cfg.zone_x)
    gate = int(runner.cfg.gate_x)
    h = out.shape[0]
    overlay = out.copy()
    cv2.rectangle(overlay, (z0, 0), (z1, h), (255, 255, 255), -1)
    out = cv2.addWeighted(overlay, 0.10, out, 0.90, 0)
    cv2.line(out, (gate, 0), (gate, h), (60, 60, 230), 2)
    cv2.putText(out, "inspection zone", (z0 + 4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, "reject gate", (gate - 78, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 255), 1, cv2.LINE_AA)
    for t in runner.tracker.tracks:
        if not t.confirmed:
            continue
        verdict = runner.verdicts.get(t.id)
        col = COLOURS.get(verdict, COLOURS[None])
        cv2.circle(out, (int(t.x), int(t.y)), 38, col, 2, cv2.LINE_AA)
        cv2.putText(out, f"#{t.id}" + (f" {verdict}" if verdict else ""), (int(t.x) - 30, int(t.y) - 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    cv2.putText(out, f"frame {idx}", (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out
