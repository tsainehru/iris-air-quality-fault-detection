from pathlib import Path
import re

import pandas

from source.cpcb_importer import make_hourly_wide


RAW_FOLDER = Path(__file__).resolve().parent.parent / "data" / "raw" / "delhi_2026"
PROCESSED_FOLDER = Path(__file__).resolve().parent.parent / "data" / "processed"
TABLE_FOLDER = Path(__file__).resolve().parent.parent / "outputs" / "tables"


def station_name_from_file(file_path):
    match = re.fullmatch(r"DELHI_(.+)_(DPCC|IITM|CPCB)_PM25_(20\d{2})_1H\.csv", file_path.name)
    if(match is None):
        raise ValueError(f"Unexpected CPCB holdout filename: {file_path.name}")
    return match.group(1), match.group(2), int(match.group(3))


def load_cpcb_holdout_file(file_path):
    station, agency, year = station_name_from_file(file_path)
    data = pandas.read_csv(file_path)
    required_columns = {"Timestamp", "PM2.5 (µg/m³)"}
    if(not required_columns.issubset(data.columns)):
        raise ValueError(f"Missing required CPCB columns in {file_path.name}")
    data = data[["Timestamp", "PM2.5 (µg/m³)"]].copy()
    data.columns = ["TIMESTAMP", "PM25"]
    data["TIMESTAMP"] = pandas.to_datetime(data["TIMESTAMP"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    data["PM25"] = pandas.to_numeric(data["PM25"], errors="coerce")
    data = data.dropna(subset=["TIMESTAMP"])
    data["STATION"] = f"{station}_{agency}"
    data["AGENCY"] = agency
    data["SOURCE_YEAR"] = year
    return data[["TIMESTAMP", "STATION", "AGENCY", "SOURCE_YEAR", "PM25"]]


def import_cpcb_holdout_folder(raw_folder=RAW_FOLDER):
    file_paths = sorted(Path(raw_folder).glob("DELHI_*_PM25_20??_1H.csv"))
    if(not file_paths):
        raise FileNotFoundError(f"No CPCB holdout CSV files found in {raw_folder}")
    imported = []
    file_report = []
    for file_path in file_paths:
        station, agency, year = station_name_from_file(file_path)
        data = load_cpcb_holdout_file(file_path)
        duplicate_count = int(data.duplicated(["TIMESTAMP", "STATION"]).sum())
        data = data.drop_duplicates(["TIMESTAMP", "STATION"], keep="first")
        expected_hours = 8784 if(pandas.Timestamp(year, 12, 31).is_leap_year) else 8760
        file_report.append({"file_name": file_path.name, "station": station, "agency": agency, "year": year, "rows_read": len(data), "valid_pm25_hours": int(data["PM25"].notna().sum()), "missing_pm25_hours": int(data["PM25"].isna().sum()), "duplicate_timestamps_removed": duplicate_count, "expected_hours": expected_hours, "timeline_hours_missing": max(expected_hours - len(data), 0), "negative_pm25_values": int((data["PM25"] < 0).sum())})
        imported.append(data)
    long_data = pandas.concat(imported, ignore_index=True).sort_values(["TIMESTAMP", "STATION"]).reset_index(drop=True)
    return long_data, pandas.DataFrame(file_report).sort_values(["station", "year"]).reset_index(drop=True)


def run_holdout_import(raw_folder=RAW_FOLDER, processed_folder=PROCESSED_FOLDER, table_folder=TABLE_FOLDER):
    long_data, file_report = import_cpcb_holdout_folder(raw_folder)
    hourly_data = make_hourly_wide(long_data)
    processed_folder = Path(processed_folder)
    table_folder = Path(table_folder)
    processed_folder.mkdir(parents=True, exist_ok=True)
    table_folder.mkdir(parents=True, exist_ok=True)
    long_data.to_csv(processed_folder / "delhi_pm25_2026_holdout_long.csv", index=False)
    hourly_data.to_csv(processed_folder / "delhi_pm25_2026_holdout_wide.csv", index=False)
    file_report.to_csv(table_folder / "cpcb_2026_holdout_import_quality_report.csv", index=False)
    return long_data, hourly_data, file_report
