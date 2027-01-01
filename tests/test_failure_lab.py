"""Each failure lab setup must start broken and be repairable."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1] / "failure_lab"
SETUPS = {
    "bakery-line": "17/67",
    "clinic-faq": "6/20",
    "leave-policy": "19/30",
    "price-book": "14/27",
    "support-desk": "2/33",
}


def score(name: str, project: Path) -> dict:
    out = subprocess.run(
        [sys.executable, str(LAB / "check.py"), name, str(project)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


@pytest.mark.parametrize("name", SETUPS)
def test_setup_starts_broken_and_repair_works(name: str, tmp_path: Path) -> None:
    project = tmp_path / name
    shutil.copytree(LAB / name / "project", project)
    assert score(name, project)["hidden"] == SETUPS[name]

    patch = LAB / "repairs" / f"{name}.patch"
    subprocess.run(["patch", "-p0", "-i", str(patch)], cwd=project, check=True)
    subprocess.run([sys.executable, "-m", "rag.ingest"], cwd=project, check=True)

    result = score(name, project)
    passed, total = result["hidden"].split("/")
    assert passed == total
    assert all(result["limits"].values())
