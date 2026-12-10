from pathlib import Path

import pandas

from source.station_screening import WIDE_DATA_PATH


BASE_FOLDER = Path(__file__).resolve().parent.parent
SCREENING_PATH = BASE_FOLDER / "outputs" / "tables" / "station_coverage_screening.csv"
CORE_DATA_PATH = BASE_FOLDER / "data" / "processed" / "delhi_pm25_core_network.csv"


def build_core_network(wide_data_path=WIDE_DATA_PATH, screening_path=SCREENING_PATH, output_path=CORE_DATA_PATH):
    data = pandas.read_csv(wide_data_path)
    screening = pandas.read_csv(screening_path)
    stations = screening.loc[screening["core_network_eligible"], "station"].tolist()
    core_data = data[["TIMESTAMP", *stations]].copy()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    core_data.to_csv(output_path, index=False)
    return core_data, stations
