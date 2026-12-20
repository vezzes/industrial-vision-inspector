import numpy as np

from ivi.monitor import LineMonitor

RNG = np.random.default_rng(0)


def _feed(mon, scores, decision="pass"):
    out = []
    for s in scores:
        out += mon.update(float(s), decision)
    return out


def test_quiet_when_the_line_behaves():
    mon = LineMonitor(8.0, 0.4)
    assert _feed(mon, RNG.normal(8.0, 0.4, 400)) == []


def test_score_drift_is_reported_once():
    mon = LineMonitor(8.0, 0.4)
    _feed(mon, RNG.normal(8.0, 0.4, 100))
    alerts = _feed(mon, RNG.normal(8.8, 0.4, 200))
    assert [a.kind for a in alerts] == ["score_drift"]


def test_rising_defect_rate_is_not_mistaken_for_drift():
    mon = LineMonitor(8.0, 0.4, max_reject_rate=0.25)
    alerts = []
    for i in range(300):
        defective = i >= 100 and i % 2 == 0
        alerts += mon.update(14.0 if defective else float(RNG.normal(8.0, 0.4)), "reject" if defective else "pass")
    assert [a.kind for a in alerts] == ["reject_rate"]


def test_alert_can_fire_again_after_recovery():
    mon = LineMonitor(8.0, 0.4)
    kinds = [a.kind for a in _feed(mon, RNG.normal(9.0, 0.4, 150))]
    _feed(mon, RNG.normal(8.0, 0.4, 200))
    kinds += [a.kind for a in _feed(mon, RNG.normal(9.0, 0.4, 150))]
    assert kinds == ["score_drift", "score_drift"]


def test_all_rejected_stream_raises_the_reject_alarm():
    mon = LineMonitor(8.0, 0.4)
    alerts = _feed(mon, np.full(150, 20.0), "reject")
    assert [a.kind for a in alerts] == ["reject_rate"] and alerts[0].item_index == 100
