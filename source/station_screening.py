from pathlib import Path

import pandas


BASE_FOLDER = Path(__file__).resolve().parent.parent
WIDE_DATA_PATH = BASE_FOLDER / "data" / "processed" / "delhi_pm25_hourly_wide.csv"
TABLE_FOLDER = BASE_FOLDER / "outputs" / "tables"
YEARS = (2023, 2024, 2025)
MINIMUM_YEARLY_COVERAGE = 70.0


def load_wide_data(file_path=WIDE_DATA_PATH):
    data = pandas.read_csv(file_path)
    data["TIMESTAMP"] = pandas.to_datetime(data["TIMESTAMP"], errors="raise")
    return data.sort_values("TIMESTAMP").reset_index(drop=True)


def coverage_report(data, years=YEARS, threshold=MINIMUM_YEARLY_COVERAGE):
    stations = [column for column in data.columns if(column != "TIMESTAMP")]
    rows = []
    for station in stations:
        row = {"station": station}
        for year in years:
            year_data = data[data["TIMESTAMP"].dt.year == year]
            row[f"coverage_{year}_percent"] = float(year_data[station].notna().mean() * 100)
        coverage_columns = [f"coverage_{year}_percent" for year in years]
        row["minimum_yearly_coverage_percent"] = min(row[column] for column in coverage_columns)
        row["core_network_eligible"] = row["minimum_yearly_coverage_percent"] >= threshold
        rows.append(row)
    return pandas.DataFrame(rows).sort_values(["core_network_eligible", "minimum_yearly_coverage_percent", "station"], ascending=[False, False, True]).reset_index(drop=True)


def peer_rankings(data, eligible_stations, training_year=2023, top_count=5):
    training = data[data["TIMESTAMP"].dt.year == training_year]
    correlations = training[eligible_stations].corr(method="pearson")
    rows = []
    for station in eligible_stations:
        ranking = correlations[station].drop(station).sort_values(ascending=False).head(top_count)
        for rank, (peer_station, correlation) in enumerate(ranking.items(), start=1):
            rows.append({"target_station": station, "peer_rank": rank, "peer_station": peer_station, "pearson_correlation_2023": correlation})
    return pandas.DataFrame(rows), correlations


def run_screening(data_path=WIDE_DATA_PATH, table_folder=TABLE_FOLDER, threshold=MINIMUM_YEARLY_COVERAGE):
    data = load_wide_data(data_path)
    report = coverage_report(data, threshold=threshold)
    eligible = report.loc[report["core_network_eligible"], "station"].tolist()
    rankings, correlations = peer_rankings(data, eligible)
    table_folder = Path(table_folder)
    table_folder.mkdir(parents=True, exist_ok=True)
    report.to_csv(table_folder / "station_coverage_screening.csv", index=False)
    rankings.to_csv(table_folder / "core_network_peer_rankings_2023.csv", index=False)
    correlations.to_csv(table_folder / "core_network_correlation_matrix_2023.csv")
    return report, rankings, correlations
