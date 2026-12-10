import pytest

from pathlib import Path

from source.config import DATA_PATH
from source.pipeline_readiness import run_readiness_check


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Requires the local CPCB core dataset")
def test_readiness_check_creates_yearly_report(tmp_path):
    report, peer_summary, peer_count = run_readiness_check(tmp_path / "readiness.csv")
    assert set(report["year"]) == {2023, 2024, 2025}
    assert peer_count in {3, 4}
    assert not peer_summary.empty
    assert Path(tmp_path / "readiness.csv").exists()
