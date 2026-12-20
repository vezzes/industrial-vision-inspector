import collections

from ivi.sim.conveyor import Conveyor, ConveyorConfig


def run_with_truth(runner, cfg: ConveyorConfig, n_frames: int):
    """Drive a LineRunner over a simulated belt; returns (decisions, track -> ground-truth item votes, fired events)."""
    conv = Conveyor(cfg)
    votes = collections.defaultdict(collections.Counter)
    decisions, fired_all, per_frame = [], [], {}
    for img, tr in conv.frames(n_frames):
        d, fired = runner.process(img, tr.index)
        decisions += d
        for t in runner.tracker.tracks:
            if t.last_frame == tr.index and not t.touches_border:
                for it in tr.items:
                    if abs(it.x - t.x) < 15 and abs(it.y - t.y) < 15:
                        votes[t.id][it.item_id] += 1
        for tid, f in fired:
            fired_all.append((tid, f, [(it.item_id, it.x) for it in tr.items]))
        per_frame[tr.index] = tr
    return decisions, votes, fired_all, conv
