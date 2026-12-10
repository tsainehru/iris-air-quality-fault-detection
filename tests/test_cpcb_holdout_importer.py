from pathlib import Path

import pytest

from source.cpcb_holdout_importer import load_cpcb_holdout_file, station_name_from_file


def test_holdout_station_name_comes_from_standard_filename():
    station, agency, year = station_name_from_file(Path("DELHI_ANAND_VIHAR_DPCC_PM25_2026_1H.csv"))
    assert station == "ANAND_VIHAR"
    assert agency == "DPCC"
    assert year == 2026


def test_real_2026_cpcb_file_loads_with_expected_columns():
    folder = Path(__file__).resolve().parent.parent / "data" / "raw" / "delhi_2026"
    file_path = folder / "DELHI_ANAND_VIHAR_DPCC_PM25_2026_1H.csv"
    if(not file_path.exists()):
        pytest.skip("Requires the local 2026 CPCB CSV export")
    data = load_cpcb_holdout_file(file_path)
    assert list(data.columns) == ["TIMESTAMP", "STATION", "AGENCY", "SOURCE_YEAR", "PM25"]
    assert data["TIMESTAMP"].notna().all()
    assert data["STATION"].eq("ANAND_VIHAR_DPCC").all()
