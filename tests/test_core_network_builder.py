from pathlib import Path

import pandas

from source.core_network_builder import build_core_network


def test_core_network_builder_keeps_only_eligible_stations(tmp_path):
    wide_path = tmp_path / "wide.csv"
    screening_path = tmp_path / "screening.csv"
    output_path = tmp_path / "core.csv"
    pandas.DataFrame({"TIMESTAMP": ["2023-01-01"], "A": [1.0], "B": [2.0]}).to_csv(wide_path, index=False)
    pandas.DataFrame({"station": ["A", "B"], "core_network_eligible": [True, False]}).to_csv(screening_path, index=False)
    data, stations = build_core_network(wide_path, screening_path, output_path)
    assert stations == ["A"]
    assert list(data.columns) == ["TIMESTAMP", "A"]
    assert output_path.exists()
