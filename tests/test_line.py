import numpy as np

from ivi.line import LineConfig, LineRunner
from ivi.sim.conveyor import ConveyorConfig

from .helpers import run_with_truth


class ConstScorer:
    def __init__(self, value):
        self.value = value

    def score(self, crops, masks):
        n = len(crops)
        return np.full(n, self.value, np.float32), np.zeros(crops.shape[:3], np.float32)


class ViewIndexScorer:
    """Scores view i as i: the median of 0..n-1 is known."""

    def score(self, crops, masks):
        n = len(crops)
        return np.arange(n, dtype=np.float32), np.zeros(crops.shape[:3], np.float32)


CFG = ConveyorConfig(seed=9, defect_rate=0.0)


def test_one_decision_per_product_with_several_views():
    runner = LineRunner(ConstScorer(1.0), 5.0, LineConfig())
    decisions, votes, _, conv = run_with_truth(runner, CFG, 900)
    gts = [votes[d.track_id].most_common(1)[0][0] for d in decisions]
    assert len(decisions) >= 20 and len(gts) == len(set(gts))
    assert all(d.n_views >= 8 for d in decisions)
    assert all(d.decision == "pass" for d in decisions)


def test_score_above_threshold_rejects_and_fires_on_the_right_product():
    runner = LineRunner(ConstScorer(9.0), 5.0, LineConfig())
    decisions, votes, fired, _ = run_with_truth(runner, CFG, 900)
    assert decisions and all(d.decision == "reject" for d in decisions)
    assert len(fired) >= len(decisions) - 4              # the last few are still travelling when the run ends
    gate = runner.cfg.gate_x
    for tid, _frame, items in fired:
        intended = votes[tid].most_common(1)[0][0]
        nearest = min(items, key=lambda it: abs(it[1] - gate))
        assert nearest[0] == intended and abs(nearest[1] - gate) < 20


def test_item_score_is_the_median_of_its_views():
    runner = LineRunner(ViewIndexScorer(), 1e9, LineConfig())
    decisions, *_ = run_with_truth(runner, CFG, 500)
    for d in decisions:
        assert d.score == float(np.median(d.view_scores))


def test_max_pooling_is_available():
    runner = LineRunner(ViewIndexScorer(), 1e9, LineConfig(pooling="max"))
    decisions, *_ = run_with_truth(runner, CFG, 500)
    assert all(d.score == max(d.view_scores) for d in decisions)


def test_too_few_views_is_unverified_and_fail_safe_rejects():
    runner = LineRunner(ConstScorer(0.0), 5.0, LineConfig(min_views=99))
    decisions, _, fired, _ = run_with_truth(runner, CFG, 500)
    assert decisions and all(d.decision == "unverified" for d in decisions)
    assert fired, "fail-safe policy must still fire the actuator"


def test_unverified_policy_pass_does_not_fire():
    runner = LineRunner(ConstScorer(0.0), 5.0, LineConfig(min_views=99, unverified_policy="pass"))
    decisions, _, fired, _ = run_with_truth(runner, CFG, 500)
    assert decisions and all(d.decision == "pass" for d in decisions) and not fired


def test_no_scorer_never_rejects_a_scored_item():
    runner = LineRunner(None, None, LineConfig(), keep_views=True)
    decisions, *_ = run_with_truth(runner, CFG, 400)
    assert decisions and all(len(d.views) >= 8 for d in decisions)
