"""Decision log (SQLite, standard library only) and evidence images for rejected products."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np

from .imageio import write_image
from .line import ItemDecision

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, started_at REAL NOT NULL, threshold REAL, meta TEXT
);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, track_id INTEGER NOT NULL,
    first_frame INTEGER, decided_frame INTEGER, n_views INTEGER, score REAL, threshold REAL,
    decision TEXT NOT NULL CHECK (decision IN ('pass','reject','unverified')),
    reject_frame INTEGER, evidence TEXT
);
CREATE TABLE IF NOT EXISTS rejects_fired (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, track_id INTEGER NOT NULL, fired_frame INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS items_run ON items (run_id, decision);
"""


def evidence_panel(crop: np.ndarray, amap: np.ndarray, score: float, threshold: float | None) -> np.ndarray:
    """Side-by-side image for the operator: the product, and where the detector looked."""
    hi = (threshold or float(amap.max())) * 1.5
    norm = np.clip(amap / max(hi, 1e-6), 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    base = np.clip(crop, 0, 255).astype(np.uint8)
    overlay = cv2.addWeighted(base, 0.55, heat, 0.45, 0)
    panel = np.hstack([base, overlay])
    label = f"score {score:.2f}" + (f" / limit {threshold:.2f}" if threshold else "")
    cv2.putText(panel, label, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


class EventStore:
    def __init__(self, path: str | Path, evidence_dir: str | Path | None = None):
        self.path = str(path)
        self.evidence_dir = Path(evidence_dir) if evidence_dir else None
        if self.evidence_dir:
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)
        self.run_id = ""

    def start_run(self, threshold: float | None, meta: dict | None = None) -> str:
        self.run_id = time.strftime("%Y%m%dT%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
        self.db.execute("INSERT INTO runs VALUES (?,?,?,?)", (self.run_id, time.time(), threshold, json.dumps(meta or {})))
        self.db.commit()
        return self.run_id

    def log_decision(self, d: ItemDecision, threshold: float | None) -> None:
        evidence = None
        if self.evidence_dir and d.decision != "pass" and d.best_view is not None:
            evidence = str(self.evidence_dir / f"{self.run_id}_item{d.track_id}.png")
            write_image(evidence, evidence_panel(d.best_view[0], d.best_view[1], d.score, threshold))
        score = None if d.score != d.score else d.score           # NaN -> NULL
        self.db.execute(
            "INSERT INTO items (run_id, track_id, first_frame, decided_frame, n_views, score, threshold, decision,"
            " reject_frame, evidence) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (self.run_id, d.track_id, d.first_frame, d.frame, d.n_views, score, threshold, d.decision, d.reject_frame,
             evidence))

    def log_fired(self, track_id: int, frame: int) -> None:
        self.db.execute("INSERT INTO rejects_fired (run_id, track_id, fired_frame) VALUES (?,?,?)",
                        (self.run_id, track_id, frame))

    def commit(self) -> None:
        self.db.commit()

    def summary(self) -> dict:
        rows = self.db.execute("SELECT decision, COUNT(*) FROM items WHERE run_id=? GROUP BY decision",
                               (self.run_id,)).fetchall()
        counts = {k: v for k, v in rows}
        total = sum(counts.values())
        return {"items": total, **{k: counts.get(k, 0) for k in ("pass", "reject", "unverified")},
                "reject_rate": (counts.get("reject", 0) + counts.get("unverified", 0)) / total if total else 0.0}

    def close(self) -> None:
        self.db.commit()
        self.db.close()
