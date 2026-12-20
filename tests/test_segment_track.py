import numpy as np

from ivi.segment import detect_items
from ivi.sim.conveyor import Conveyor, ConveyorConfig
from ivi.track import Tracker


def _frames(seed=7, n=200, **kw):
    return list(Conveyor(ConveyorConfig(seed=seed, defect_rate=0.0, **kw)).frames(n))


def test_detects_every_fully_visible_item():
    for img, tr in _frames()[40::30]:
        dets, _ = detect_items(img)
        for it in tr.items:
            if 50 < it.x < 590:
                assert any(np.hypot(d.cx - it.x, d.cy - it.y) < 6 for d in dets), (tr.index, it.item_id)


def test_detection_is_unaffected_by_global_dimming():
    for img, _ in _frames()[60::40]:
        dim = (img.astype(np.float32) * 0.6).astype(np.uint8)
        assert len(detect_items(img)[0]) == len(detect_items(dim)[0])


def test_empty_belt_has_no_detections():
    conv = Conveyor(ConveyorConfig(seed=1))
    img = next(iter(conv.frames(1)))[0]
    assert detect_items(img)[0] == []


def test_one_track_per_physical_item():
    tracker, votes = Tracker(), {}
    for img, tr in _frames(n=700):
        dets, _ = detect_items(img)
        tracker.update(tr.index, dets)
        for t in tracker.tracks:
            if t.last_frame == tr.index and not t.touches_border:
                for it in tr.items:
                    if abs(it.x - t.x) < 15 and abs(it.y - t.y) < 15:
                        votes.setdefault(t.id, set()).add(it.item_id)
    assert votes
    assert all(len(v) == 1 for v in votes.values()), "a track jumped between two products"
    items = [next(iter(v)) for v in votes.values()]
    assert len(items) == len(set(items)), "one product got two tracks"


def test_track_survives_two_missed_detections():
    tracker = Tracker()
    frames = _frames(n=260)
    ids = set()
    for img, tr in frames:
        dets, _ = detect_items(img)
        if tr.index in (110, 111):
            dets = []                            # detector drop-out
        tracker.update(tr.index, dets)
        for t in tracker.tracks:
            if t.confirmed and 150 < t.x < 400:
                ids.add(t.id)
    # every id that was ever seen mid-frame must belong to a distinct product; there are no extra fragments
    assert len(ids) <= len({it.item_id for _, tr in frames for it in tr.items if 150 < it.x < 400})


def test_tracker_estimates_belt_speed():
    tracker = Tracker()
    for img, tr in _frames(n=300):
        tracker.update(tr.index, detect_items(img)[0])
    assert abs(tracker.belt_velocity() - 6.0) < 0.5
