"""requirements.txt and pyproject.toml name the same dependencies."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent
# Declared in pyproject.toml but left out of requirements.txt.
NOT_IN_REQUIREMENTS = {"ast"}


def test_requirements_match_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = set(project["dependencies"])
    for extra, deps in project["optional-dependencies"].items():
        if extra not in NOT_IN_REQUIREMENTS:
            declared |= set(deps)

    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    listed = {line.split("#", 1)[0].strip() for line in lines} - {""}

    assert listed == declared
