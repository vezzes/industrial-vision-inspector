"""Folder mode: reference_samples/ and defect_samples/ in, model and report out. Uses a random-initialised backbone, so
the tests need no weights and no network; they check the mechanics, not the quality of detection."""

import csv
import json
import shutil

import numpy as np
import pytest

from ivi import folder
from ivi.cli import main
from ivi.features import ResNetFeatures
from ivi.imageio import read_bgr, write_image
from ivi.pipeline import Model
from ivi.sim.export import export_folder_layout

# Cyrillic, written as escapes so that every file in the repository stays ASCII; the tests need a non-ASCII
# name because OpenCV cannot open such paths on Windows.
NON_ASCII = "\u043e\u0431\u0440\u0430\u0437\u0446\u044b"


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    root = tmp_path_factory.mktemp("s") / f"samples_{NON_ASCII}"          # non-ASCII on purpose: this broke OpenCV on Windows
    export_folder_layout(root, n_reference=16, n_defect_per_kind=2, seed=91)
    return root


@pytest.fixture(scope="module")
def ext():
    return ResNetFeatures(None)


def test_discover_reads_reference_and_defect_kinds(samples):
    ref, defects = folder.discover(samples)
    assert len(ref) == 16
    assert sorted({k for _, k in defects}) == ["blowhole", "chip", "crack", "discoloration", "foreign", "mold"]
    assert len(defects) == 12


def test_flat_defect_images_get_the_kind_defect(samples, tmp_path):
    shutil.copytree(samples / folder.REFERENCE_DIR, tmp_path / folder.REFERENCE_DIR)
    (tmp_path / folder.DEFECT_DIR).mkdir()
    shutil.copy(next((samples / folder.DEFECT_DIR / "crack").glob("*.png")), tmp_path / folder.DEFECT_DIR / "a.png")
    _, defects = folder.discover(tmp_path)
    assert [k for _, k in defects] == ["defect"]


def test_missing_reference_folder_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="init-folder"):
        folder.discover(tmp_path)


def test_too_few_reference_images_is_an_error(samples, tmp_path):
    (tmp_path / folder.REFERENCE_DIR).mkdir()
    for p in sorted((samples / folder.REFERENCE_DIR).glob("*.png"))[:5]:
        shutil.copy(p, tmp_path / folder.REFERENCE_DIR / p.name)
    with pytest.raises(ValueError, match="at least"):
        folder.discover(tmp_path)


def test_init_folder_creates_layout_and_guide(tmp_path):
    root = folder.init_folder(tmp_path / f"my product {NON_ASCII}")
    assert (root / folder.REFERENCE_DIR).is_dir() and (root / folder.DEFECT_DIR).is_dir()
    text = (root / "README.txt").read_text(encoding="utf-8")
    assert "reference_samples" in text and "never used for training" in text


def test_split_is_reproducible_disjoint_and_complete():
    paths = [folder.Path(f"{i}.png") for i in range(30)]
    a = folder.split_reference(paths, 0.2, 0.2, seed=3)
    b = folder.split_reference(paths, 0.2, 0.2, seed=3)
    assert a == b
    train, cal, test = a
    assert len(cal) == 6 and len(test) == 6 and len(train) == 18
    assert set(train) | set(cal) | set(test) == set(paths)
    assert not (set(train) & set(cal)) and not (set(train) & set(test)) and not (set(cal) & set(test))
    assert folder.split_reference(paths, 0.2, 0.0, seed=3)[2] == []


def test_split_rejects_silly_fractions():
    with pytest.raises(ValueError):
        folder.split_reference([folder.Path("a.png")] * 10, 0.5, 0.5, 0)


def test_calibrate_is_an_observed_quantile():
    scores = list(np.arange(1.0, 101.0))
    assert folder.calibrate(scores, 0.05) == 96.0
    assert folder.calibrate([1.0, 2.0, 3.0], 0.01) == 3.0              # too few images: the highest score
    with pytest.raises(ValueError):
        folder.calibrate(scores, 0.0)


def test_small_calibration_set_is_warned_about():
    w: list[str] = []
    folder._calibration_warnings(10, 0.01, w)
    assert w and "100" in w[0]
    w.clear()
    folder._calibration_warnings(150, 0.01, w)
    assert not w


def test_prep_crops_resizes_and_keeps_the_stride():
    img = np.zeros((100, 200, 3), np.uint8)
    img[:, 100:] = 255
    out = folder.Prep(64, 32, (0.5, 0.0, 1.0, 1.0))(img)
    assert out.shape == (32, 64, 3) and out.dtype == np.float32 and out.min() == 255     # only the bright half is left
    with pytest.raises(ValueError, match="multiples"):
        folder.Prep(60, 32)


def test_pick_prep_uses_the_longer_side_and_warns_on_mixed_aspect(tmp_path):
    for i, shape in enumerate([(100, 200), (100, 200), (200, 100)]):
        write_image(tmp_path / f"{i}.png", np.zeros((*shape, 3), np.uint8))
    w: list[str] = []
    prep = folder.pick_prep(sorted(tmp_path.glob("*.png")), 128, folder.FULL_FRAME, w)
    assert max(prep.width, prep.height) == 128 and prep.width % 8 == 0 and prep.height % 8 == 0
    assert any("aspect" in x for x in w)


def test_parse_roi():
    assert folder.parse_roi(None) == folder.FULL_FRAME
    assert folder.parse_roi("0.1,0.2,0.9,0.8") == (0.1, 0.2, 0.9, 0.8)
    for bad in ("1,2,3", "0.5,0,0.4,1", "a,b,c,d", "0,0,1.5,1"):
        with pytest.raises(ValueError):
            folder.parse_roi(bad)


def test_images_with_non_ascii_names_round_trip(tmp_path):
    img = (np.random.default_rng(0).random((20, 30, 3)) * 255).astype(np.uint8)
    p = tmp_path / f"sample {NON_ASCII} 1.png"
    write_image(p, img)
    assert p.exists() and np.array_equal(read_bgr(p), img)


def test_unreadable_files_are_reported_not_ignored(tmp_path):
    (tmp_path / "x.png").write_bytes(b"not an image")
    (tmp_path / "empty.png").write_bytes(b"")
    for name in ("x.png", "empty.png", "missing.png"):
        with pytest.raises(OSError):
            read_bgr(tmp_path / name)


def test_evaluate_folder_writes_a_valid_report_and_keeps_parts_apart(samples, ext, tmp_path):
    out = tmp_path / f"report_{NON_ASCII}"
    res = folder.evaluate_folder(samples, ext, out, size=128, coreset_ratio=0.1, max_bank=400, seed=5)
    sp = res["split"]
    assert sp["train"] + sp["calibration"] + sp["held_out_reference"] == 16 and sp["defect_samples"] == 12
    assert set(res["by_kind"]) == {"blowhole", "chip", "crack", "discoloration", "foreign", "mold"}
    assert 0.0 <= res["auroc"] <= 1.0 and res["false_reject"]["n"] == sp["held_out_reference"]
    assert any("calibration images" in w for w in res["warnings"])
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))      # strict JSON: no NaN
    assert report["threshold"] == pytest.approx(res["threshold"])
    rows = read_rows(out / "scores.csv")
    parts = {r["part"] for r in rows}
    assert parts == {"calibration", "held_out", "defect_sample"}
    assert not ({r["file"] for r in rows if r["part"] == "held_out"} & {r["file"] for r in rows if r["part"] == "calibration"})
    assert (out / "model" / "memory.npz").exists()
    assert "False rejects" in folder.format_report(res)


def test_defect_samples_do_not_influence_the_model(samples, ext, tmp_path):
    with_defects = folder.fit_folder(samples, tmp_path / "a", ext, size=96, max_bank=300, seed=2)
    shutil.copytree(samples / folder.REFERENCE_DIR, tmp_path / "ref_only" / folder.REFERENCE_DIR)
    without = folder.fit_folder(tmp_path / "ref_only", tmp_path / "b", ext, size=96, max_bank=300, seed=2)
    assert with_defects["threshold"] == without["threshold"]
    assert np.array_equal(np.load(tmp_path / "a" / "memory.npz")["bank"], np.load(tmp_path / "b" / "memory.npz")["bank"])
    assert "defect_samples_flagged" in with_defects and "defect_samples_flagged" not in without


def test_fit_save_load_score_round_trip(samples, ext, tmp_path):
    folder.fit_folder(samples, tmp_path / "m", ext, size=96, max_bank=300, seed=2)
    model = folder.FolderModel.load(tmp_path / "m", ext)
    assert (model.prep.width, model.prep.height) == (96, 96)
    summary = folder.score_folder(samples / folder.DEFECT_DIR / "crack", model, tmp_path / "s.csv", tmp_path / "ev")
    assert summary["images"] == 2 and summary["pass"] + summary["reject"] == 2
    rows = read_rows(tmp_path / "s.csv")
    assert [r["verdict"] for r in rows] == [model.verdict(float(r["score"])) for r in rows]
    assert len(list((tmp_path / "ev").glob("*.png"))) == summary["reject"]


def test_models_of_the_two_modes_are_not_interchangeable(samples, ext, tmp_path, tiny_model):
    folder.fit_folder(samples, tmp_path / "m", ext, size=96, max_bank=300, seed=2)
    with pytest.raises(ValueError, match="folder-mode"):
        Model.load(tmp_path / "m", ext)
    tiny_model.save(tmp_path / "line")
    with pytest.raises(ValueError, match="not a folder-mode"):
        folder.FolderModel.load(tmp_path / "line", ext)


def test_folder_model_refuses_other_backbone_weights(samples, ext, tmp_path):
    folder.fit_folder(samples, tmp_path / "m", ext, size=96, max_bank=300, seed=2)
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    meta["pretrained_backbone"] = True
    (tmp_path / "m" / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="backbone"):
        folder.FolderModel.load(tmp_path / "m", ext)


def test_score_folder_on_an_empty_folder_is_an_error(samples, ext, tmp_path):
    folder.fit_folder(samples, tmp_path / "m", ext, size=96, max_bank=300, seed=2)
    (tmp_path / "none").mkdir()
    with pytest.raises(FileNotFoundError):
        folder.score_folder(tmp_path / "none", folder.FolderModel.load(tmp_path / "m", ext), tmp_path / "s.csv")


def test_cli_folder_workflow(samples, tmp_path, capsys):
    work = tmp_path / f"my product {NON_ASCII}"
    assert main(["init-folder", str(work)]) == 0
    shutil.rmtree(work / folder.REFERENCE_DIR)
    shutil.copytree(samples / folder.REFERENCE_DIR, work / folder.REFERENCE_DIR)
    shutil.copytree(samples / folder.DEFECT_DIR, work / folder.DEFECT_DIR, dirs_exist_ok=True)
    common = ["--no-pretrained", "--size", "96"]
    assert main(["eval-folder", str(work), *common]) == 0
    assert (work / "ivi_report" / "report.json").exists()
    assert main(["fit-folder", str(work), *common]) == 0
    assert (work / "model" / "meta.json").exists()
    capsys.readouterr()
    assert main(["score-folder", str(work / folder.DEFECT_DIR / "mold"), "--no-pretrained", "--model", str(work / "model"),
                 "--out", str(tmp_path / "out.csv")]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])["images"] == 2


def test_export_folder_layout_is_what_discover_reads(samples):
    ref, defects = folder.discover(samples)
    assert all(p.suffix == ".png" for p in ref) and all(p.parent.name == k for p, k in defects)
