import json
import sqlite3

import pytest

from ivi.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and "ivi" in capsys.readouterr().out


def test_train_then_run_end_to_end(tmp_path, capsys):
    model = tmp_path / "m"
    assert main(["train", "--no-pretrained", "--out", str(model), "--n-train", "12", "--n-cal", "16"]) == 0
    assert (model / "memory.npz").exists() and (model / "meta.json").exists()
    db, ev = tmp_path / "l.db", tmp_path / "ev"
    assert main(["run", "--no-pretrained", "--model", str(model), "--items", "14", "--defect-rate", "0.4",
                 "--db", str(db), "--evidence", str(ev), "--snapshot", str(tmp_path / "s.png")]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["items"] >= 14 and summary["pass"] + summary["reject"] + summary["unverified"] == summary["items"]
    n = sqlite3.connect(db).execute("SELECT COUNT(*) FROM items").fetchone()[0]
    assert n == summary["items"]


def test_run_refuses_a_model_trained_with_other_weights(tmp_path):
    model = tmp_path / "m"
    main(["train", "--no-pretrained", "--out", str(model), "--n-train", "12", "--n-cal", "16"])
    meta = json.loads((model / "meta.json").read_text())
    meta["pretrained_backbone"] = True
    (model / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="backbone"):
        main(["run", "--no-pretrained", "--model", str(model), "--items", "3", "--db", str(tmp_path / "l.db"),
              "--evidence", str(tmp_path / "e"), "--snapshot", ""])


def test_export_synthetic_writes_the_layout(tmp_path):
    assert main(["export-synthetic", "--out", str(tmp_path), "--n-train", "3", "--n-test-good", "2",
                 "--n-test-per-defect", "1"]) == 0
    assert (tmp_path / "cheese" / "train" / "good").is_dir() and (tmp_path / "cheese" / "ground_truth" / "crack").is_dir()
