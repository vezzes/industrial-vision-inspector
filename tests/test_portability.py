"""Moving the line layer to another product or camera: segmentation settings, line settings from a file, frames from
video or image folders, preview of the segmentation, training from footage instead of the simulator."""

import json
from dataclasses import replace

import cv2
import numpy as np
import pytest
import yaml

from ivi.cli import main
from ivi.features import ResNetFeatures
from ivi.imageio import write_image
from ivi.line import LineConfig, LineRunner
from ivi.pipeline import Model, TrainConfig, train_from_frames
from ivi.preview import preview_segmentation
from ivi.segment import DEFAULT_SEGMENT, SegmentConfig, detect_items
from ivi.sim.conveyor import Conveyor, ConveyorConfig
from ivi.video import frames_from

# Cyrillic, written as escapes so that every file in the repository stays ASCII; the tests need a non-ASCII
# name because OpenCV cannot open such paths on Windows.
NON_ASCII = "\u043e\u0431\u0440\u0430\u0437\u0446\u044b"


def sim_frames(n, seed, defect_rate=0.0):
    yield from Conveyor(ConveyorConfig(seed=seed, defect_rate=defect_rate)).frames(n)


def hit_rate(dets, truth, tol=6):
    return np.mean([any(abs(x - d.cx) < tol and abs(y - d.cy) < tol for d in dets) for x, y in truth])


# ----- segmentation settings ------------------------------------------------------------------------------------
def test_default_segment_config_changes_nothing():
    for img, _ in sim_frames(60, 11):
        a, la = detect_items(img)
        b, lb = detect_items(img, SegmentConfig())
        assert a == b and np.array_equal(la, lb)
    assert SegmentConfig() == DEFAULT_SEGMENT


def test_belt_colour_method_finds_products_like_chroma_and_survives_a_colour_change():
    chroma_hits, belt_hits = [], []
    for img, tr in sim_frames(150, 4, 0.2):
        truth = [(t.x, t.y) for t in tr.items if 40 <= t.x <= 600]
        if not truth:
            continue
        swapped = np.ascontiguousarray(img[..., ::-1])         # blue belt becomes orange, yellow product becomes blue
        c, _ = detect_items(img)
        b, _ = detect_items(img, SegmentConfig(method="belt_colour"))
        sc, _ = detect_items(swapped)
        sb, _ = detect_items(swapped, SegmentConfig(method="belt_colour"))
        chroma_hits.append(hit_rate(c, truth))
        belt_hits.append(hit_rate(b, truth))
        assert sc == [] or hit_rate(sc, truth) == 0           # the chroma rule is tied to a warm product on a cool belt
        assert sb == b                                          # distance from the belt colour does not care which colours
    assert np.mean(chroma_hits) > 0.95 and np.mean(belt_hits) > 0.95


def test_area_limits_are_settings_now():
    frames = [im for im, _ in sim_frames(80, 3)]
    full = [d for f in frames for d in detect_items(f)[0] if not d.touches_border]
    assert full                                                 # whole blocks are found with the default limits
    for cfg in (SegmentConfig(min_area=100, max_area=300),     # far smaller than a block
                SegmentConfig(min_area=5000, max_area=7000)):  # far larger than a block
        # only products cut by the frame edge may survive: they are kept whatever their size
        assert all(d.touches_border for f in frames for d in detect_items(f, cfg)[0])


def test_bad_segment_settings_are_rejected():
    for kw in ({"method": "magic"}, {"crop": 100}, {"crop": 16}, {"min_area": 500, "max_area": 400}, {"colour_distance": 0}):
        with pytest.raises(ValueError):
            SegmentConfig(**kw)


def test_line_config_from_dict_checks_keys_and_geometry():
    cfg = LineConfig.from_dict({"zone_x": [100, 300], "gate_x": 500, "segment": {"method": "belt_colour", "crop": 64}})
    assert cfg.zone_x == (100.0, 300.0) and cfg.segment.method == "belt_colour" and cfg.segment.crop == 64
    for bad in ({"zone_xx": [1, 2]}, {"segment": {"metod": "chroma"}}, {"zone_x": [300, 100]}, {"zone_x": [100, 700], "gate_x": 600},
                {"pooling": "mean"}, {"unverified_policy": "maybe"}):
        with pytest.raises(ValueError):
            LineConfig.from_dict(bad)


def test_line_settings_reach_the_tracker_and_the_crop():
    runner = LineRunner(None, None, LineConfig(track_gate_px=12.0, track_max_misses=2,
                                               segment=SegmentConfig(crop=64)), keep_views=True)
    assert runner.tracker.gate == 12.0
    decisions = []
    for img, tr in sim_frames(200, 8):
        decisions += runner.process(img, tr.index)[0]
    views = [v for d in decisions for v in d.views]
    assert views and all(v[0].shape == (64, 64, 3) and v[1].shape == (64, 64) for v in views)


# ----- saved models -----------------------------------------------------------------------------------------------
def test_models_saved_before_the_segment_setting_existed_still_load(tiny_model, tmp_path):
    tiny_model.save(tmp_path / "m")
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    del meta["line"]["segment"], meta["line"]["track_gate_px"], meta["line"]["track_max_misses"]
    (tmp_path / "m" / "meta.json").write_text(json.dumps(meta))
    loaded = Model.load(tmp_path / "m", ResNetFeatures(None))
    assert loaded.line.segment == DEFAULT_SEGMENT and loaded.line.track_gate_px == 30.0


def test_custom_line_settings_survive_save_and_load(tiny_model, tmp_path):
    line = LineConfig(zone_x=(120.0, 400.0), gate_x=560.0,
                      segment=SegmentConfig(method="belt_colour", colour_distance=33.0, min_area=700, max_area=6000))
    replace(tiny_model, line=line).save(tmp_path / "m")
    loaded = Model.load(tmp_path / "m", ResNetFeatures(None))
    assert loaded.line == line and loaded.runner().cfg.segment == line.segment


# ----- frames from video or folders ----------------------------------------------------------------------------
@pytest.fixture()
def frame_folder(tmp_path):
    d = tmp_path / f"frames_{NON_ASCII}"
    for i in range(7):
        img = np.full((40, 60, 3), i * 30, np.uint8)
        img[:5, :10] = (255, 0, 0)
        write_image(d / f"{i:04d}.png", img)
    return d


def test_frames_from_a_folder_keep_order_and_support_stride_and_rotation(frame_folder):
    frames = list(frames_from(frame_folder))
    assert len(frames) == 7 and [int(f[20, 30, 0]) for f in frames] == [0, 30, 60, 90, 120, 150, 180]
    assert [int(f[20, 30, 0]) for f in frames_from(frame_folder, stride=3)] == [0, 90, 180]
    assert len(list(frames_from(frame_folder, max_frames=2))) == 2
    r = next(frames_from(frame_folder, rotate=90))
    assert r.shape == (60, 40, 3) and tuple(r[0, -1]) == (255, 0, 0)       # top-left corner goes to top-right
    assert next(frames_from(frame_folder, rotate=180))[-1, -1].tolist() == [255, 0, 0]


def test_frames_from_bad_input(frame_folder, tmp_path):
    with pytest.raises(FileNotFoundError):
        list(frames_from(tmp_path / "nope"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        list(frames_from(tmp_path / "empty"))
    (tmp_path / "a.txt").write_text("x")
    with pytest.raises(ValueError, match="video"):
        list(frames_from(tmp_path / "a.txt"))
    with pytest.raises(ValueError):
        list(frames_from(frame_folder, rotate=45))
    with pytest.raises(ValueError):
        list(frames_from(frame_folder, stride=0))


def test_frames_from_a_video_file_with_a_non_ascii_path(tmp_path):
    path = tmp_path / f"video_{NON_ASCII}" / f"line_{NON_ASCII}.avi"
    path.parent.mkdir()
    writer = cv2.VideoWriter(str(tmp_path / "plain.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write MJPG video")
    for i in range(9):
        writer.write(np.full((48, 64, 3), 20 * i, np.uint8))
    writer.release()
    (tmp_path / "plain.avi").replace(path)
    assert len(list(frames_from(path))) == 9


# ----- preview ------------------------------------------------------------------------------------------------------
def test_preview_reports_areas_and_gives_starting_values():
    frames = [im for im, _ in sim_frames(90, 13)][10::12]
    montage, stats = preview_segmentation(frames, DEFAULT_SEGMENT)
    assert montage.ndim == 3 and montage.shape[2] == 3 and stats["frames"] == len(frames)
    a, s = stats["area_px"], stats["starting_values"]
    assert 900 < a["median"] < 7000 and 0 < s["min_area"] < a["median"] < s["max_area"]


def test_preview_of_a_blank_belt_says_what_to_change():
    blank = [np.full((240, 640, 3), (150, 108, 64), np.uint8)] * 2
    _, stats = preview_segmentation(blank, DEFAULT_SEGMENT)
    assert stats["frames_with_no_product"] == 2 and "segment.method" in stats["hint"]
    with pytest.raises(ValueError):
        preview_segmentation([], DEFAULT_SEGMENT)


# ----- training from footage ------------------------------------------------------------------------------------
SMALL = TrainConfig(n_train_items=8, n_cal_items=8, view_subsample=3, coreset_ratio=0.1, max_bank=600)


def test_train_from_frames_gives_a_working_model(tmp_path):
    ext = ResNetFeatures(None)
    model = train_from_frames(lambda: (im for im, _ in sim_frames(330, 21)), lambda: (im for im, _ in sim_frames(330, 22)),
                              SMALL, LineConfig(), extractor=ext, min_items=4)
    assert model.meta["source"] == "footage" and model.meta["n_train_products"] >= 4 and model.threshold > 0
    assert any("calibration products" in w for w in model.meta["warnings"])
    model.save(tmp_path / "m")
    runner = Model.load(tmp_path / "m", ext).runner()
    decisions = []
    for im, tr in sim_frames(200, 23, 0.3):
        decisions += runner.process(im, tr.index)[0]
    assert decisions and {d.decision for d in decisions} <= {"pass", "reject", "unverified"}


def test_train_from_frames_explains_an_empty_result():
    blank = lambda: (np.full((240, 640, 3), (150, 108, 64), np.uint8) for _ in range(150))  # noqa: E731
    with pytest.raises(ValueError, match="preview-segmentation"):
        train_from_frames(blank, blank, SMALL, extractor=ResNetFeatures(None), min_items=4)
    with pytest.raises(ValueError, match="no frames"):
        train_from_frames(lambda: iter(()), blank, SMALL, extractor=ResNetFeatures(None))


# ----- command line ----------------------------------------------------------------------------------------------
def test_cli_preview_train_and_run_from_footage(tmp_path, capsys):
    folders = {}
    for name, seed in (("train", 31), ("cal", 32), ("stream", 33)):
        d = tmp_path / f"{name}_{NON_ASCII}"
        for i, (img, _) in enumerate(sim_frames(330, seed, 0.3 if name == "stream" else 0.0)):
            write_image(d / f"{i:04d}.jpg", img)
        folders[name] = d
    cfg = tmp_path / "line.yaml"
    cfg.write_text(yaml.safe_dump({"zone_x": [150, 430], "gate_x": 590, "segment": {"method": "belt_colour", "colour_distance": 40}}))

    assert main(["preview-segmentation", str(folders["train"]), "--line-config", str(cfg), "--out", str(tmp_path / "p.png")]) == 0
    stats = json.loads(capsys.readouterr().out.split("\npreview written")[0])
    assert (tmp_path / "p.png").exists() and stats["products_per_frame_mean"] > 0

    model_dir = tmp_path / f"model_{NON_ASCII}"
    assert main(["train", "--no-pretrained", "--line-config", str(cfg), "--train-video", str(folders["train"]),
                 "--cal-video", str(folders["cal"]), "--n-train", "8", "--n-cal", "8", "--min-items", "4",
                 "--out", str(model_dir)]) == 0
    meta = json.loads((model_dir / "meta.json").read_text())
    assert meta["source"] == "footage" and meta["line"]["segment"]["method"] == "belt_colour"
    capsys.readouterr()

    assert main(["run", "--no-pretrained", "--model", str(model_dir), "--video", str(folders["stream"]),
                 "--db", str(tmp_path / "l.db"), "--evidence", str(tmp_path / "ev"), "--snapshot", ""]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["items"] >= 3


def test_cli_train_needs_both_videos(tmp_path):
    with pytest.raises(SystemExit, match="together"):
        main(["train", "--no-pretrained", "--train-video", str(tmp_path), "--out", str(tmp_path / "m")])
