
import numpy
import pandas

from source.config import (DRIFT_WINDOW_HOURS, EPSILON, MIN_VALID_PEERS, PERSISTENCE_WINDOW_HOURS,
                           TEMPORAL_MIN_HISTORY, TEMPORAL_WINDOW_HOURS,
                           TIMESTAMP_COLUMN, TRAIN_YEAR)


class FeatureEngineer:

    def __init__(self, data, peer_selector, peer_count=3, min_valid_peers=MIN_VALID_PEERS):
        self.data = data.copy()
        self.peer_selector = peer_selector
        self.station_columns = peer_selector.station_columns
        self.peer_count = peer_count
        self.min_valid_peers = min(min_valid_peers, peer_count)
        self.change_thresholds = self._fit_change_thresholds()

    def _fit_change_thresholds(self):
        training = self.data[self.data[TIMESTAMP_COLUMN].dt.year == TRAIN_YEAR]
        thresholds = {}
        for station in self.station_columns:
            changes = training[station].diff().abs().dropna()
            thresholds[station] = float(changes.quantile(0.75)) if(not changes.empty) else numpy.nan
        return thresholds

    def _get_peer_names(self, target_station):
        return list(self.peer_selector.get_top_peers(target_station, self.peer_count).index)

    def calculate_peer_median(self, target_station):
        peer_data = self.data[self._get_peer_names(target_station)]
        valid_count = peer_data.notna().sum(axis=1)
        return peer_data.median(axis=1, skipna=True).where(valid_count >= self.min_valid_peers)

    def calculate_peer_disagreement(self, target_station):
        peer_median = self.calculate_peer_median(target_station)
        return (self.data[target_station] - peer_median).abs() / (peer_median.abs() + EPSILON) * 100

    def calculate_rolling_mad(self, target_station, window_size=TEMPORAL_WINDOW_HOURS):
        history = self.data[target_station].shift(1)
        values = history.to_numpy(dtype=float)
        result = numpy.full(len(values), numpy.nan)
        for end_index in range(min(window_size - 1, len(values))):
            window = values[:end_index + 1]
            if(numpy.sum(~numpy.isnan(window)) >= TEMPORAL_MIN_HISTORY):
                result[end_index] = numpy.median(numpy.abs(window - numpy.median(window)))
        if(len(values) >= window_size):
            windows = numpy.lib.stride_tricks.sliding_window_view(values, window_size)
            medians = numpy.median(windows, axis=1)
            mad = numpy.median(numpy.abs(windows - medians[:, None]), axis=1)
            valid = numpy.sum(~numpy.isnan(windows), axis=1) >= TEMPORAL_MIN_HISTORY
            result[window_size - 1:] = numpy.where(valid, mad, numpy.nan)
        return pandas.Series(result, index=self.data.index)

    def calculate_temporal_anomaly(self, target_station, window_size=TEMPORAL_WINDOW_HOURS):
        history = self.data[target_station].shift(1)
        median = history.rolling(window=window_size, min_periods=TEMPORAL_MIN_HISTORY).median()
        mad = self.calculate_rolling_mad(target_station, window_size)
        return 0.6745 * (self.data[target_station] - median).abs() / (mad + EPSILON)

    def calculate_persistence(self, target_station, window_size=PERSISTENCE_WINDOW_HOURS):
        return self.data[target_station].rolling(window=window_size, min_periods=window_size).std()

    def calculate_drift_trend(self, target_station, window_size=DRIFT_WINDOW_HOURS):
        disagreement = self.calculate_peer_disagreement(target_station)
        return disagreement.rolling(window=window_size, min_periods=window_size).apply(
            lambda values: numpy.polyfit(numpy.arange(len(values)), values, 1)[0], raw=True)

    def calculate_event_coherence(self, target_station):
        peers = self._get_peer_names(target_station)
        target_change = self.data[target_station].diff()
        target_unusual = target_change.abs() >= self.change_thresholds[target_station]
        peer_changes = self.data[peers].diff()
        peer_unusual = pandas.DataFrame({peer: peer_changes[peer].abs() >= self.change_thresholds[peer]
                                          for peer in peers})
        same_direction = peer_changes.mul(numpy.sign(target_change), axis=0) > 0
        qualifying = peer_unusual & same_direction & peer_changes.notna()
        available = peer_changes.notna().sum(axis=1)
        return (qualifying.sum(axis=1) / available).where(
            (available >= self.min_valid_peers) & target_unusual)

    def calculate_features_for_station(self, target_station):
        return pandas.DataFrame({"TIMESTAMP": self.data[TIMESTAMP_COLUMN], "PM25": self.data[target_station],
                                 "STATION": target_station,
                                 "TEMPORAL_ANOMALY": self.calculate_temporal_anomaly(target_station),
                                 "PEER_DISAGREEMENT": self.calculate_peer_disagreement(target_station),
                                 "EVENT_COHERENCE": self.calculate_event_coherence(target_station),
                                 "PERSISTENCE": self.calculate_persistence(target_station),
                                 "DRIFT_TREND": self.calculate_drift_trend(target_station)})

    def calculate_features_for_all_stations(self):
        return pandas.concat([self.calculate_features_for_station(station) for station in self.station_columns],
                             ignore_index=True)
