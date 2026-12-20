import math

import numpy as np
import pytest

from ivi.evaluate import ItemRecord, StreamResult, auroc, summarise, wilson
from ivi.line import ItemDecision


def _rec(gt, score, kind=None, severity=None, decision=None):
    thr = 5.0
    d = ItemDecision(gt or 0, 0, 9, [score] * 9, score, decision or ("reject" if score > thr else "pass"), None,
                     0.0, 0.0, 0)
    return ItemRecord(d, gt, kind, severity)


def test_auroc_basics():
    assert auroc([2, 3], [0, 1]) == 1.0
    assert auroc([0, 1], [2, 3]) == 0.0
    assert auroc([1], [1]) == 0.5
    assert math.isnan(auroc([], [1]))


def test_wilson_interval_contains_the_rate_and_is_ordered():
    lo, hi = wilson(3, 100)
    assert lo < 0.03 < hi and 0 <= lo < hi <= 1
    assert math.isnan(wilson(0, 0)[0])


def test_rates_at_the_threshold():
    res = StreamResult(records=[_rec(0, 1.0), _rec(1, 2.0), _rec(2, 9.0), _rec(3, 8.0, "crack", 0.9),
                                _rec(4, 3.0, "discoloration", 0.35)], traversed_ids={0, 1, 2, 3, 4})
    out = summarise([res], 5.0)
    assert out["false_reject"]["k"] == 1 and out["false_reject"]["n"] == 3
    assert out["defect_recall"]["k"] == 1 and out["defect_recall"]["n"] == 2
    assert out["by_defect"]["crack"]["recall"]["rate"] == 1.0 and out["by_defect"]["discoloration"]["recall"]["rate"] == 0.0
    # goods 1, 2, 9; defects 8 and 3: each defect beats two of the three goods -> 4 of 6 pairs
    assert out["auroc_item"] == pytest.approx(4 / 6)


def test_ground_truth_ids_that_repeat_across_streams_are_not_double_decisions():
    """Regression: every stream numbers its products from 0, so item 5 of stream A and item 5 of stream B are two
    different products. Counting them together reported dozens of phantom 'double decisions'."""
    a = StreamResult(records=[_rec(i, 1.0) for i in range(5)], traversed_ids=set(range(5)))
    b = StreamResult(records=[_rec(i, 1.0) for i in range(5)], traversed_ids=set(range(5)))
    t = summarise([a, b], 5.0)["tracking"]
    assert t["products_with_more_than_one_decision"] == 0 and t["products_without_decision"] == 0
    assert t["decisions"] == 10


def test_missing_and_duplicate_decisions_are_counted_within_a_stream():
    res = StreamResult(records=[_rec(0, 1.0), _rec(1, 1.0), _rec(1, 1.0), _rec(4, 1.0)], traversed_ids={0, 1, 2, 3, 4})
    t = summarise([res], 5.0)["tracking"]
    assert t["products_with_more_than_one_decision"] == 1 and t["products_without_decision"] == 2


def test_products_still_on_the_belt_at_the_end_are_not_counted_as_missed():
    res = StreamResult(records=[_rec(0, 1.0), _rec(1, 1.0)], traversed_ids={0, 1, 2, 3})
    assert summarise([res], 5.0)["tracking"]["products_without_decision"] == 0


def test_pooling_comparison_reports_all_three_rules():
    recs = [_rec(i, 1.0 + 0.01 * i) for i in range(30)] + [_rec(100 + i, 9.0, "mold", 0.8) for i in range(5)]
    out = summarise([StreamResult(records=recs)], 5.0)["pooling"]
    assert set(out) >= {"single_view", "max_over_views", "median_over_views"}
    assert np.isclose(out["median_over_views"]["auroc"], 1.0)
