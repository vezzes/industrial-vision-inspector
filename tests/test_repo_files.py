"""The files that are not Python still have to be valid: a workflow that does not parse fails on GitHub, not here."""

import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_parses_and_names_the_entry_point():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert meta["project"]["scripts"]["ivi"] == "ivi.cli:main"
    assert meta["project"]["license"] == "MIT"


def test_every_yaml_file_parses():
    files = list(ROOT.glob(".github/**/*.yml")) + list(ROOT.glob("*.yml")) + list(ROOT.glob("configs/*.yaml")) + list(ROOT.glob("examples/*.yaml"))
    assert files, "expected at least the CI workflow"
    for f in files:
        assert yaml.safe_load(f.read_text()) is not None, f


def test_ci_workflow_has_the_expected_shape():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert "jobs" in wf and "test" in wf["jobs"]
    steps = wf["jobs"]["test"]["steps"]
    assert all(isinstance(s.get("name", ""), str) for s in steps)
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "ruff check" in text and "pytest" in text


def test_license_and_readme_exist():
    assert (ROOT / "LICENSE").read_text().startswith("MIT License")
    assert (ROOT / "README.md").stat().st_size > 2000


def test_no_personal_files_are_packaged():
    banned = ("cv", "resume", "\u0440\u0435\u0437\u044e\u043c\u0435", "passport")      # the third is "resume" in Russian
    names = [p.name.lower() for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]
    assert not [n for n in names if any(b in n.split(".")[0].split("_") for b in banned)]


def test_example_line_config_loads_and_equals_the_simulated_defaults():
    from ivi.line import LineConfig
    cfg = LineConfig.from_dict(yaml.safe_load((ROOT / "examples" / "line.yaml").read_text()))
    assert cfg == LineConfig()


def test_adaptation_guide_names_the_folders_the_code_expects():
    from ivi.folder import DEFECT_DIR, REFERENCE_DIR
    text = (ROOT / "docs" / "ADAPTING.md").read_text()
    assert REFERENCE_DIR in text and DEFECT_DIR in text and "examples/line.yaml" in text
