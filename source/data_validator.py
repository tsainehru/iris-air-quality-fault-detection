import pandas
from source.config import (TIMESTAMP_COLUMN,TRAIN_YEAR,VALIDATION_YEAR,TEST_YEAR,)

class DataValidator:
    def __init__(self, data):
        self.data = data
        self.station_columns = [column for column in data.columns if(column != TIMESTAMP_COLUMN)]

    def missing_values_by_station(self):
        return self.data[self.station_columns].isna().sum()

    def completeness_by_station(self):
        total_rows = len(self.data)
        available_counts = self.data[self.station_columns].notna().sum()
        return (available_counts / total_rows) * 100

    def available_station_count(self):
        return self.data[self.station_columns].notna().sum(axis=1)

    def hours_with_minimum_stations(self, minimum_stations=4):
        counts = self.available_station_count()
        return (counts >= minimum_stations).sum()

    def yearly_summary(self):
        summary = {}
        for year in [TRAIN_YEAR, VALIDATION_YEAR, TEST_YEAR]:
            year_data = self.data[self.data[TIMESTAMP_COLUMN].dt.year == year]
            summary[year] = {
                "rows": len(year_data),
                "missing_by_station": year_data[self.station_columns].isna().sum(),
                "completeness_by_station":
                    year_data[self.station_columns].notna().sum() / len(year_data) * 100,
                "hours_with_4_or_more_stations":
                    (year_data[self.station_columns].notna().sum(axis=1) >= 4).sum()
            }
        return summary
