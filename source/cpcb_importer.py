from pathlib import Path
import re

import pandas


RAW_FOLDER = Path(__file__).resolve().parent.parent / "data" / "raw" / "delhi"
PROCESSED_FOLDER = Path(__file__).resolve().parent.parent / "data" / "processed"
TABLE_FOLDER = Path(__file__).resolve().parent.parent / "outputs" / "tables"


def station_name_from_file(file_path):
    match = re.fullmatch(r"DELHI_(.+)_(DPCC|IITM|CPCB)_PM25_(20\d{2})_1H\.xlsx", file_path.name)
    if(match is None):
        raise ValueError(f"Unexpected CPCB filename: {file_path.name}")
    return match.group(1), match.group(2), int(match.group(3))


def load_cpcb_file(file_path):
    station, agency, year = station_name_from_file(file_path)
    raw = pandas.read_excel(file_path, header=None)
    header_rows = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq("From Date")]
    if(len(header_rows) != 1):
        raise ValueError(f"Could not find exactly one hourly-table header in {file_path.name}")
    first_row = int(header_rows[0]) + 1
    data = raw.iloc[first_row:, :3].copy()
    data.columns = ["TIMESTAMP", "TO_TIMESTAMP", "PM25"]
    data["TIMESTAMP"] = pandas.to_datetime(data["TIMESTAMP"], format="%d-%m-%Y %H:%M", errors="coerce")
    data["PM25"] = pandas.to_numeric(data["PM25"], errors="coerce")
    data = data.dropna(subset=["TIMESTAMP"])
    data["STATION"] = f"{station}_{agency}"
    data["AGENCY"] = agency
    data["SOURCE_YEAR"] = year
    return data[["TIMESTAMP", "STATION", "AGENCY", "SOURCE_YEAR", "PM25"]]


def import_cpcb_folder(raw_folder=RAW_FOLDER):
    file_paths = sorted(Path(raw_folder).glob("DELHI_*_PM25_20??_1H.xlsx"))
    if(not file_paths):
        raise FileNotFoundError(f"No CPCB Excel files found in {raw_folder}")
    imported = []
    file_report = []
    for file_path in file_paths:
        station, agency, year = station_name_from_file(file_path)
        data = load_cpcb_file(file_path)
        duplicate_count = int(data.duplicated(["TIMESTAMP", "STATION"]).sum())
        data = data.drop_duplicates(["TIMESTAMP", "STATION"], keep="first")
        expected_hours = 8784 if(pandas.Timestamp(year, 12, 31).is_leap_year) else 8760
        file_report.append({"file_name": file_path.name, "station": station, "agency": agency, "year": year, "rows_read": len(data), "valid_pm25_hours": int(data["PM25"].notna().sum()), "missing_pm25_hours": int(data["PM25"].isna().sum()), "duplicate_timestamps_removed": duplicate_count, "expected_hours": expected_hours, "timeline_hours_missing": max(expected_hours - len(data), 0), "negative_pm25_values": int((data["PM25"] < 0).sum())})
        imported.append(data)
    long_data = pandas.concat(imported, ignore_index=True).sort_values(["TIMESTAMP", "STATION"]).reset_index(drop=True)
    return long_data, pandas.DataFrame(file_report).sort_values(["station", "year"]).reset_index(drop=True)


def make_hourly_wide(long_data):
    hourly = long_data.pivot(index="TIMESTAMP", columns="STATION", values="PM25").sort_index()
    full_timeline = pandas.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    return hourly.reindex(full_timeline).rename_axis("TIMESTAMP").reset_index()


def run_import(raw_folder=RAW_FOLDER, processed_folder=PROCESSED_FOLDER, table_folder=TABLE_FOLDER):
    long_data, file_report = import_cpcb_folder(raw_folder)
    hourly_data = make_hourly_wide(long_data)
    processed_folder = Path(processed_folder)
    table_folder = Path(table_folder)
    processed_folder.mkdir(parents=True, exist_ok=True)
    table_folder.mkdir(parents=True, exist_ok=True)
    long_data.to_csv(processed_folder / "delhi_pm25_hourly_long.csv", index=False)
    hourly_data.to_csv(processed_folder / "delhi_pm25_hourly_wide.csv", index=False)
    file_report.to_csv(table_folder / "cpcb_import_quality_report.csv", index=False)
    return long_data, hourly_data, file_report
