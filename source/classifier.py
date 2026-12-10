
import copy

import numpy
import pandas


class InterpretableQualityClassifier:

    def __init__(self, scale=1.0, enabled_components=None):
        self.scale = scale
        self.enabled_components = enabled_components or {"temporal", "peer", "coherence", "persistence", "drift"}
        self.thresholds = None

    def fit(self, training_features):
        valid = training_features.copy()
        self.thresholds = {
            "temporal": float(valid["TEMPORAL_ANOMALY"].quantile(0.98)),
            "peer": float(valid["PEER_DISAGREEMENT"].quantile(0.90)),
            "persistence": float(valid["PERSISTENCE"].quantile(0.02)),
            "drift": float(valid["DRIFT_TREND"].quantile(0.90)),
            "coherence": 2.0 / 3.0,
        }
        return self

    def clone_with_scale(self, scale):
        candidate = copy.deepcopy(self)
        candidate.scale = scale
        return candidate

    def predict(self, features):
        if(self.thresholds is None):
            raise RuntimeError("Fit the classifier before predicting.")
        result = features.copy()
        result["CLASSIFICATION"] = "NORMAL"
        missing_target = result["PM25"].isna()
        missing_peer = result["PEER_DISAGREEMENT"].isna()
        required_missing = missing_target | (missing_peer if("peer" in self.enabled_components) else False)
        result.loc[required_missing, "CLASSIFICATION"] = "UNCERTAIN"

        temporal = result["TEMPORAL_ANOMALY"] >= self.thresholds["temporal"] * self.scale
        peer = (result["PEER_DISAGREEMENT"] >= self.thresholds["peer"] * self.scale if("peer" in self.enabled_components) else pandas.Series(True, index=result.index))
        flatline = (result["PERSISTENCE"] <= self.thresholds["persistence"] / self.scale if("persistence" in self.enabled_components) else pandas.Series(False, index=result.index))
        drift = (result["DRIFT_TREND"] >= self.thresholds["drift"] * self.scale if("drift" in self.enabled_components) else pandas.Series(False, index=result.index))
        coherent = (result["EVENT_COHERENCE"] >= self.thresholds["coherence"] if("coherence" in self.enabled_components) else pandas.Series(False, index=result.index))

        likely_event = temporal & coherent & ~missing_target
        likely_fault = ((temporal & peer & ~coherent) | (flatline & peer & ~coherent) | (peer & drift & ~coherent)) & ~required_missing
        result.loc[likely_event, "CLASSIFICATION"] = "LIKELY_REAL_EVENT"
        result.loc[likely_fault, "CLASSIFICATION"] = "LIKELY_SENSOR_FAULT"
        return result

    def saveable_thresholds(self):
        if(self.thresholds is None):
            return {}
        return {"scale": self.scale, **self.thresholds}
