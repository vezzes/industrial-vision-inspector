import numpy as np
import pytest

from ivi.detector import PatchMemoryDetector
from ivi.features import ResNetFeatures
from ivi.pipeline import Model
from ivi.segment import detect_items, extract_crop
from ivi.sim.conveyor import Conveyor, ConveyorConfig


def _crops(seed, defect_rate, n, kinds=None):
    cfg = ConveyorConfig(seed=seed, defect_rate=defect_rate, **({"defect_kinds": kinds} if kinds else {}))
    conv = Conveyor(cfg)
    crops, masks, seen = [], [], set()
    for img, tr in conv.frames(60 * n):
        dets, labels = detect_items(img)
        for d in dets:
            truth = [it for it in tr.items if abs(it.x - d.cx) < 6 and abs(it.y - d.cy) < 6]
            if not d.touches_border and 200 < d.cx < 420 and truth and truth[0].item_id not in seen:
                seen.add(truth[0].item_id)
                c, m = extract_crop(img, labels, d, None, None)
                crops.append(c)
                masks.append(m)
        if len(crops) >= n:
            break
    return np.stack(crops), np.stack(masks)


@pytest.fixture(scope="module")
def fitted():
    crops, masks = _crops(1, 0.0, 14)
    return PatchMemoryDetector(ResNetFeatures(None), coreset_ratio=0.1, max_bank=500).fit(crops, masks)


def test_bank_is_a_subset_of_the_right_width(fitted):
    assert fitted.bank.shape[1] == 384 and 256 <= fitted.bank.shape[0] <= fitted.n_train_patches


def test_defective_products_score_higher_than_good_ones(fitted):
    good, gm = _crops(2, 0.0, 12)
    bad, bm = _crops(3, 1.0, 12, kinds=("mold", "blowhole", "chip"))
    sg, _ = fitted.score(good, gm)
    sb, _ = fitted.score(bad, bm)
    assert np.mean(sb) > np.mean(sg)


def test_maps_are_zero_outside_the_product_region(fitted):
    good, gm = _crops(2, 0.0, 3)
    _, maps = fitted.score(good, gm)
    far = np.zeros_like(gm[0])
    far[:3, :3] = True
    assert maps[0][:3, :3].max() == 0.0 and far.any()
    assert maps.shape == good.shape[:3]


def test_scores_are_deterministic(fitted):
    good, gm = _crops(2, 0.0, 3)
    a, _ = fitted.score(good, gm)
    b, _ = fitted.score(good, gm)
    assert np.array_equal(a, b)


def test_save_load_roundtrip_and_no_pickle(fitted, tmp_path):
    p = tmp_path / "memory.npz"
    fitted.save(p)
    with np.load(p, allow_pickle=False) as z:                  # raises if the file held a pickled object
        assert set(z.files) == {"bank", "n_train_patches"}
    again = PatchMemoryDetector.load(p, ResNetFeatures(None))
    again.extractor.net.load_state_dict(fitted.extractor.net.state_dict())
    good, gm = _crops(2, 0.0, 2)
    assert np.allclose(fitted.score(good, gm)[0], again.score(good, gm)[0], atol=1e-4)


def test_fit_requires_to_be_called_before_score():
    with pytest.raises(AssertionError):
        PatchMemoryDetector(ResNetFeatures(None)).score(np.zeros((1, 96, 96, 3), np.float32), np.ones((1, 96, 96), bool))


def test_model_refuses_a_backbone_of_a_different_kind(tiny_model, tmp_path):
    tiny_model.save(tmp_path / "m")
    import json
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    meta["pretrained_backbone"] = True                         # pretend it was trained with real weights
    (tmp_path / "m" / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="backbone"):
        Model.load(tmp_path / "m", ResNetFeatures(None))
