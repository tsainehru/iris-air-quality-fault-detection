
import numpy
import pandas
from sklearn.ensemble import IsolationForest


FEATURE_COLUMNS = ["TEMPORAL_ANOMALY", "PEER_DISAGREEMENT", "EVENT_COHERENCE", "PERSISTENCE", "DRIFT_TREND"]


class BaselineSuite:

    def __init__(self):
        self.iqr_bounds = {}
        self.hampel_threshold = None
        self.peer_threshold = None
        self.isolation_forest = None
        self.feature_medians = None

    def fit(self, training_features):
        for station, values in training_features.groupby("STATION"):
            q1 = values["PM25"].quantile(0.25)
            q3 = values["PM25"].quantile(0.75)
            iqr = q3 - q1
            self.iqr_bounds[station] = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))
        self.hampel_threshold = float(training_features["TEMPORAL_ANOMALY"].quantile(0.98))
        self.peer_threshold = float(training_features["PEER_DISAGREEMENT"].quantile(0.90))
        matrix = training_features[FEATURE_COLUMNS].replace([numpy.inf, -numpy.inf], numpy.nan)
        self.feature_medians = matrix.median()
        matrix = matrix.fillna(self.feature_medians)
        self.isolation_forest = IsolationForest(contamination=0.02, random_state=20260917, n_estimators=200)
        self.isolation_forest.fit(matrix)
        return self

    def predict(self, features):
        result = features[["TIMESTAMP", "STATION", "PM25"]].copy()
        result["IQR"] = False
        for station, (lower, upper) in self.iqr_bounds.items():
            rows = result["STATION"] == station
            result.loc[rows, "IQR"] = (result.loc[rows, "PM25"] < lower) | (result.loc[rows, "PM25"] > upper)
        result["HAMPEL_MAD"] = features["TEMPORAL_ANOMALY"] >= self.hampel_threshold
        result["SPATIOTEMPORAL_PEER"] = features["PEER_DISAGREEMENT"] >= self.peer_threshold
        matrix = features[FEATURE_COLUMNS].replace([numpy.inf, -numpy.inf], numpy.nan).fillna(self.feature_medians)
        result["ISOLATION_FOREST"] = self.isolation_forest.predict(matrix) == -1
        return result
