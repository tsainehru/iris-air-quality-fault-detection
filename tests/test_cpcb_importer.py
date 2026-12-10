from pathlib import Path

import pandas

import pytest

from source.cpcb_importer import load_cpcb_file, make_hourly_wide, station_name_from_file


def test_station_name_comes_from_standard_filename():
    station, agency, year = station_name_from_file(Path("DELHI_IGI_AIRPORT_T3_IITM_PM25_2024_1H.xlsx"))
    assert station == "IGI_AIRPORT_T3"
    assert agency == "IITM"
    assert year == 2024


def test_hourly_wide_contains_every_hour_between_bounds():
    data = pandas.DataFrame({"TIMESTAMP": pandas.to_datetime(["2023-01-01 00:00", "2023-01-01 02:00"]), "STATION": ["ALIPUR", "ALIPUR"], "PM25": [20.0, 40.0]})
    wide = make_hourly_wide(data)
    assert len(wide) == 3
    assert pandas.isna(wide.loc[1, "ALIPUR"])


def test_real_cpcb_file_loads_with_expected_columns():
    folder = Path(__file__).resolve().parent.parent / "data" / "raw" / "delhi"
    file_path = next(folder.glob("DELHI_*_PM25_2023_1H.xlsx"), None)
    if(file_path is None):
        pytest.skip("Requires a local 2023 CPCB Excel export")
    data = load_cpcb_file(file_path)
    assert list(data.columns) == ["TIMESTAMP", "STATION", "AGENCY", "SOURCE_YEAR", "PM25"]
    assert data["TIMESTAMP"].notna().all()
