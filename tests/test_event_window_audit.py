import pytest

from source.config import DATA_PATH
from source.event_window_audit import audit_event_windows


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Requires the local CPCB core dataset")
def test_documented_event_windows_have_enough_data_for_evaluation(tmp_path):
    audit = audit_event_windows(output_path=tmp_path / "event_audit.csv")
    assert len(audit) == 3
    assert audit["independently_documented"].all()
    assert audit["eligible_for_event_preservation_metric"].all()
