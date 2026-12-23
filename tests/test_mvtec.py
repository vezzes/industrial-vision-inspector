import cv2
import numpy as np
import pytest

from ivi import mvtec
from ivi.sim.export import export_mvtec_layout


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    export_mvtec_layout(root, "cheese", n_train=10, n_test_good=6, n_test_per_defect=3, seed=77)
    return root


def test_layout_is_what_the_loader_expects(dataset):
    train, test = mvtec.load_category(dataset, "cheese")
    assert len(train) == 10
    kinds = sorted({t.kind for t in test})
    assert kinds == ["blowhole", "chip", "crack", "discoloration", "foreign", "good", "mold"]
    assert all(t.mask_path is not None and t.mask_path.exists() for t in test if t.kind != "good")
    assert all(t.mask_path is None for t in test if t.kind == "good")


def test_masks_cover_some_pixels_and_match_image_size(dataset):
    _, test = mvtec.load_category(dataset, "cheese")
    for t in [x for x in test if x.kind != "good"][:6]:
        m = cv2.imread(str(t.mask_path), cv2.IMREAD_GRAYSCALE)
        assert m.shape == cv2.imread(str(t.path)).shape[:2] and m.any()


def test_evaluate_category_returns_both_levels(dataset):
    res = mvtec.evaluate_category(dataset, "cheese", None, coreset_ratio=0.1, max_bank=500)
    assert res["test_good"] == 6 and res["test_defective"] == 18 and res["pretrained_backbone"] is False
    assert 0.0 <= res["image_auroc"] <= 1.0 and 0.0 <= res["pixel_auroc_subsampled"] <= 1.0
    assert set(res["image_auroc_by_defect"]) == {"blowhole", "chip", "crack", "discoloration", "foreign", "mold"}


def test_missing_mask_is_an_error(dataset, tmp_path):
    import shutil
    shutil.copytree(dataset, tmp_path / "c")
    next((tmp_path / "c" / "cheese" / "ground_truth" / "crack").glob("*.png")).unlink()
    with pytest.raises(FileNotFoundError, match="mask"):
        mvtec.load_category(tmp_path / "c", "cheese")


def test_empty_train_split_is_an_error(tmp_path):
    (tmp_path / "x" / "train" / "good").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        mvtec.load_category(tmp_path, "x")


def test_test_split_needs_both_kinds(dataset, tmp_path):
    import shutil
    shutil.copytree(dataset / "cheese" / "train", tmp_path / "y" / "train")
    shutil.copytree(dataset / "cheese" / "test" / "good", tmp_path / "y" / "test" / "good")
    with pytest.raises(ValueError, match="both"):
        mvtec.load_category(tmp_path, "y")


def test_unreadable_image_is_reported(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(OSError):
        mvtec.read_image(bad)


def test_read_mask_without_a_path_is_empty():
    assert not mvtec.read_mask(None).any()
    assert mvtec.read_mask(None).dtype == np.bool_


def test_evaluate_all_runs_every_category_and_reports_the_failures(dataset, tmp_path):
    import shutil
    for name in ("cheese_a", "cheese_b"):
        shutil.copytree(dataset / "cheese", tmp_path / name)
    shutil.copytree(dataset / "cheese", tmp_path / "broken")
    next((tmp_path / "broken" / "ground_truth" / "crack").glob("*.png")).unlink()
    (tmp_path / "not_a_category").mkdir()
    assert mvtec.list_categories(tmp_path) == ["broken", "cheese_a", "cheese_b"]
    res = mvtec.evaluate_all(tmp_path, None, max_train=6)
    assert sorted(res["categories"]) == ["cheese_a", "cheese_b"] and list(res["errors"]) == ["broken"]
    assert "mask" in res["errors"]["broken"] and res["n_categories_evaluated"] == 2
    assert 0.0 <= res["mean_image_auroc"] <= 1.0


def test_evaluate_all_without_categories_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="categories"):
        mvtec.evaluate_all(tmp_path, None)
