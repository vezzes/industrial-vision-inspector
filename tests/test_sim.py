import numpy as np
import pytest

from ivi.sim.conveyor import Conveyor, ConveyorConfig
from ivi.sim.product import DEFECT_TYPES, Defect, render_product


def test_same_seed_same_frames():
    a = [img for img, _ in Conveyor(ConveyorConfig(seed=3)).frames(25)]
    b = [img for img, _ in Conveyor(ConveyorConfig(seed=3)).frames(25)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_different_seed_different_frames():
    a = next(iter(Conveyor(ConveyorConfig(seed=3)).frames(1)))[0]
    b = next(iter(Conveyor(ConveyorConfig(seed=4)).frames(1)))[0]
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("kind", DEFECT_TYPES)
def test_every_defect_kind_marks_pixels(kind):
    p = render_product(np.random.default_rng(1), Defect(kind, 1.0))
    assert p.defect_mask.any(), kind
    assert p.defect is not None and p.defect.kind == kind


def test_good_product_has_no_defect_mask():
    p = render_product(np.random.default_rng(1), None)
    assert not p.defect_mask.any() and p.defect is None


def test_defect_rate_zero_gives_only_good_items():
    conv = Conveyor(ConveyorConfig(seed=5, defect_rate=0.0))
    list(conv.frames(600))
    assert conv.item_truth and all(d is None for d in conv.item_truth.values())


def test_defect_rate_one_gives_only_defective_items():
    conv = Conveyor(ConveyorConfig(seed=5, defect_rate=1.0))
    list(conv.frames(600))
    assert conv.item_truth and all(d is not None for d in conv.item_truth.values())


def test_masks_requested_only_when_asked():
    conv = Conveyor(ConveyorConfig(seed=5, defect_rate=1.0))
    frames = list(conv.frames(300, with_masks=True))
    masks = [it.defect_mask_frame for _, tr in frames for it in tr.items if it.defect_mask_frame is not None]
    assert masks and all(m.dtype == bool and m.shape == (240, 640) for m in masks)
    conv2 = Conveyor(ConveyorConfig(seed=5, defect_rate=1.0))
    assert all(it.defect_mask_frame is None for _, tr in conv2.frames(300) for it in tr.items)


def test_belt_texture_tiles_without_a_seam():
    conv = Conveyor(ConveyorConfig(seed=2))
    tex = conv.belt.astype(float)
    seam = np.abs(tex[:, 0] - tex[:, -1]).mean()
    inside = np.abs(tex[:, 100] - tex[:, 101]).mean()
    assert seam < 4 * inside + 1.0


def test_product_is_a_block_about_twice_as_long_as_wide():
    p = render_product(np.random.default_rng(4), None)
    ys, xs = np.where(p.alpha > 0.5)
    length, width = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    assert 70 <= length <= 90 and 35 <= width <= 50 and 1.6 < length / width < 2.2


@pytest.mark.parametrize("kind", [k for k in DEFECT_TYPES if k != "chip"])
def test_defect_marks_only_pixels_that_belong_to_the_block(kind):
    for seed in range(6):
        p = render_product(np.random.default_rng(seed), Defect(kind, 0.9))
        assert p.defect_mask.any()
        assert not (p.defect_mask & (p.alpha <= 0.3)).any(), (kind, seed)


def test_chip_removes_material_and_marks_what_was_removed():
    clean = render_product(np.random.default_rng(3), None)
    chipped = render_product(np.random.default_rng(3), Defect("chip", 1.0))
    assert chipped.alpha.sum() < clean.alpha.sum() - 20
    assert (clean.alpha[chipped.defect_mask] > 0.5).all()


def test_blocks_lie_roughly_along_the_belt():
    from ivi.sim.product import ORIENTATION_JITTER_DEG, sample_angle
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = sample_angle(rng) % 180
        assert min(a, 180 - a) <= ORIENTATION_JITTER_DEG + 1e-9


def test_products_on_the_belt_do_not_overlap():
    conv = Conveyor(ConveyorConfig(seed=8, defect_rate=0.0))
    for _, tr in conv.frames(400):
        xs = sorted(it.x for it in tr.items)
        assert all(b - a > 70 for a, b in zip(xs, xs[1:], strict=False))
