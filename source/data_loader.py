
import pandas

from source.config import DATA_PATH, MINIMUM_STATION_COUNT, TEST_YEAR, TIMESTAMP_COLUMN, STATION_COLUMNS, TRAIN_YEAR, VALIDATION_YEAR


class AirQualityDataset:

    def __init__(self, file_path=DATA_PATH):
        self.file_path = file_path
        self.data = None

    def load(self):
        self.data = pandas.read_csv(self.file_path)
        self._validate_columns()
        self._parse_timestamps()
        self._sort_data()
        self._validate_timeline()
        return self.data.copy()

    def _validate_columns(self):
        if(TIMESTAMP_COLUMN not in self.data.columns):
            raise ValueError(f"Missing required timestamp column: {TIMESTAMP_COLUMN}")
        discovered_stations = [column for column in self.data.columns if(column != TIMESTAMP_COLUMN)]
        if(len(discovered_stations) < MINIMUM_STATION_COUNT):
            raise ValueError(f"At least {MINIMUM_STATION_COUNT} station columns are required.")
        STATION_COLUMNS[:] = discovered_stations

    def _parse_timestamps(self):
        self.data[TIMESTAMP_COLUMN] = pandas.to_datetime(self.data[TIMESTAMP_COLUMN], errors="raise")

    def _sort_data(self):
        self.data = self.data.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)

    def _validate_timeline(self):
        duplicate_count = self.check_duplicates()
        if(duplicate_count):
            raise ValueError(f"Dataset contains {duplicate_count} duplicate timestamps.")
        if(not self.data[TIMESTAMP_COLUMN].is_monotonic_increasing):
            raise ValueError("Timestamps are not in chronological order.")

    def check_duplicates(self):
        return int(self.data[TIMESTAMP_COLUMN].duplicated().sum())

    def split_by_year(self):
        if(self.data is None):
            raise RuntimeError("Call load() before splitting the dataset.")
        return tuple(self.data[self.data[TIMESTAMP_COLUMN].dt.year == year].copy() for year in (TRAIN_YEAR, VALIDATION_YEAR, TEST_YEAR))

    def data_for_year(self, year):
        if(self.data is None):
            raise RuntimeError("Call load() before requesting a year.")
        return self.data[self.data[TIMESTAMP_COLUMN].dt.year == year].copy()
