import json

import numpy as np

from ivi.features import ResNetFeatures
from ivi.pipeline import Model


def test_threshold_and_reference_are_sane(tiny_model):
    assert np.isfinite(tiny_model.threshold) and tiny_model.threshold > 0
    assert tiny_model.meta["cal_score_quantiles"]["0.5"] < tiny_model.threshold
    assert all(60 < v < 160 for v in tiny_model.ref_level)     # belt level, BGR, 0..255 scale
    assert tiny_model.meta["n_cal_scores"] >= 20


def test_save_and_load_keep_threshold_and_line_config(tiny_model, tmp_path):
    tiny_model.save(tmp_path / "m")
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    assert meta["pretrained_backbone"] is False and meta["threshold"] == tiny_model.threshold
    back = Model.load(tmp_path / "m", ResNetFeatures(None))
    assert back.threshold == tiny_model.threshold
    assert back.line.zone_x == tiny_model.line.zone_x and back.ref_level == tiny_model.ref_level


def test_runner_uses_the_model_threshold_and_flat_field(tiny_model):
    r = tiny_model.runner()
    assert r.threshold == tiny_model.threshold and r.cfg.ref_level == tiny_model.ref_level
