import sqlite3

import cv2
import numpy as np
import pytest

from ivi.line import ItemDecision
from ivi.store import EventStore, evidence_panel


def _decision(tid, decision, score=9.0, best=True):
    crop = np.full((96, 96, 3), 120, np.float32)
    amap = np.zeros((96, 96), np.float32)
    amap[40:50, 40:50] = score
    return ItemDecision(tid, 100 + tid, 9, [score] * 9, score, decision, 130 + tid if decision != "pass" else None,
                        300.0, 120.0, 60 + tid, (crop, amap) if best else None)


def test_decisions_are_logged_and_summarised(tmp_path):
    st = EventStore(tmp_path / "l.db", tmp_path / "ev")
    st.start_run(5.0)
    st.log_decision(_decision(1, "pass", 3.0), 5.0)
    st.log_decision(_decision(2, "reject", 9.0), 5.0)
    st.log_fired(2, 131)
    assert st.summary() == {"items": 2, "pass": 1, "reject": 1, "unverified": 0, "reject_rate": 0.5}
    st.close()
    rows = sqlite3.connect(tmp_path / "l.db").execute("SELECT decision, evidence FROM items ORDER BY track_id").fetchall()
    assert rows[0] == ("pass", None) and rows[1][0] == "reject" and rows[1][1].endswith("item2.png")


def test_evidence_image_exists_only_for_non_passes(tmp_path):
    st = EventStore(tmp_path / "l.db", tmp_path / "ev")
    st.start_run(5.0)
    st.log_decision(_decision(1, "pass"), 5.0)
    st.log_decision(_decision(2, "reject"), 5.0)
    st.close()
    files = sorted(p.name for p in (tmp_path / "ev").iterdir())
    assert len(files) == 1 and files[0].endswith("item2.png")
    assert cv2.imread(str(tmp_path / "ev" / files[0])).shape == (96, 192, 3)


def test_nan_score_is_stored_as_null(tmp_path):
    st = EventStore(tmp_path / "l.db")
    st.start_run(None)
    st.log_decision(_decision(1, "unverified", float("nan"), best=False), None)
    st.close()
    assert sqlite3.connect(tmp_path / "l.db").execute("SELECT score FROM items").fetchone() == (None,)


def test_database_rejects_an_unknown_decision(tmp_path):
    st = EventStore(tmp_path / "l.db")
    st.start_run(None)
    with pytest.raises(sqlite3.IntegrityError):
        st.db.execute("INSERT INTO items (run_id, track_id, decision) VALUES ('x', 1, 'maybe')")


def test_evidence_panel_shows_the_hot_region():
    crop = np.full((96, 96, 3), 120, np.float32)
    amap = np.zeros((96, 96), np.float32)
    amap[10:20, 10:20] = 10.0
    panel = evidence_panel(crop, amap, 10.0, 5.0)
    right = panel[:, 96:]
    assert right[15, 15].astype(int)[2] > right[80, 80].astype(int)[2]       # red channel: hot spot vs cold
