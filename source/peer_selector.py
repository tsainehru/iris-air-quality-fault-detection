
import pandas

from source.config import PEER_COUNT_CANDIDATES, TIMESTAMP_COLUMN, TRAIN_YEAR


class PeerSelector:

    def __init__(self, data):
        self.data = data.copy()
        self.station_columns = [column for column in self.data.columns if(column != TIMESTAMP_COLUMN)]
        self.training_data = self.data[self.data[TIMESTAMP_COLUMN].dt.year == TRAIN_YEAR].copy()
        self._correlations = self.training_data[self.station_columns].corr(method="pearson")

    def calculate_correlation_matrix(self):
        return self._correlations.copy()

    def get_ranked_peers(self, target_station):
        self._check_station(target_station)
        return self._correlations[target_station].drop(target_station).sort_values(ascending=False)

    def get_all_peer_rankings(self):
        return {station: self.get_ranked_peers(station) for station in self.station_columns}

    def get_top_peers(self, target_station, number_of_peers=3):
        if(number_of_peers < 1 or number_of_peers >= len(self.station_columns)):
            raise ValueError("number_of_peers must be smaller than the number of stations.")
        return self.get_ranked_peers(target_station).head(number_of_peers)

    def get_all_top_peers(self, number_of_peers=3):
        return {station: self.get_top_peers(station, number_of_peers) for station in self.station_columns}

    def choose_peer_count(self, validation_data, candidates=PEER_COUNT_CANDIDATES):
        rows = []
        for peer_count in candidates:
            for station in self.station_columns:
                peers = list(self.get_top_peers(station, peer_count).index)
                peer_values = validation_data[peers]
                valid = peer_values.notna().sum(axis=1) >= min(2, peer_count)
                median = peer_values.median(axis=1, skipna=True)
                difference = (validation_data[station] - median).abs() / (median.abs() + 1e-6)
                rows.append({"peer_count": peer_count, "station": station,
                             "feature_availability": float(valid.mean()),
                             "median_relative_peer_difference": float(difference[valid].median())})
        score_table = pandas.DataFrame(rows)
        summaries = score_table.groupby("peer_count", as_index=False).agg(
            feature_availability=("feature_availability", "mean"),
            median_relative_peer_difference=("median_relative_peer_difference", "mean"),
        ).sort_values(["feature_availability", "median_relative_peer_difference", "peer_count"],
                      ascending=[False, True, True]).reset_index(drop=True)
        return int(summaries.loc[0, "peer_count"]), score_table, summaries

    def _check_station(self, station):
        if(station not in self.station_columns):
            raise ValueError(f"Unknown station: {station}")
