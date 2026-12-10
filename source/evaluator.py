
import numpy
import pandas
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


class Evaluator:

    def attach_truth(self, predictions, truth_labels):
        merged = predictions.merge(truth_labels, on=["TIMESTAMP", "STATION"], how="left")
        merged["TRUE_FAULT"] = merged["TRUE_FAULT"].fillna(0).astype(int)
        merged["FAULT_TYPE"] = merged["FAULT_TYPE"].fillna("NONE")
        return merged

    def synthetic_metrics(self, predictions, truth_labels, predicted_column="CLASSIFICATION"):
        data = self.attach_truth(predictions, truth_labels)
        if(predicted_column == "CLASSIFICATION"):
            predicted_fault = data[predicted_column].eq("LIKELY_SENSOR_FAULT")
        else:
            predicted_fault = data[predicted_column].fillna(False).astype(bool)
        return self._metric_row(data["TRUE_FAULT"], predicted_fault, "OVERALL")

    def per_fault_metrics(self, predictions, truth_labels, predicted_column="CLASSIFICATION"):
        data = self.attach_truth(predictions, truth_labels)
        rows = []
        for fault_type in sorted(truth_labels["FAULT_TYPE"].unique()):
            subset = data[(data["FAULT_TYPE"] == fault_type) | (data["FAULT_TYPE"] == "NONE")]
            if(predicted_column == "CLASSIFICATION"):
                predicted_fault = subset[predicted_column].eq("LIKELY_SENSOR_FAULT")
            else:
                predicted_fault = subset[predicted_column].fillna(False).astype(bool)
            rows.append(self._metric_row(subset["TRUE_FAULT"], predicted_fault, fault_type))
        return pandas.DataFrame(rows)

    def per_severity_metrics(self, predictions, truth_labels, predicted_column="CLASSIFICATION"):
        if("SEVERITY" not in truth_labels.columns):
            return pandas.DataFrame()
        data = self.attach_truth(predictions, truth_labels)
        rows = []
        for severity in sorted(truth_labels["SEVERITY"].unique()):
            subset = data[(data["SEVERITY"] == severity) | (data["FAULT_TYPE"] == "NONE")]
            predicted_fault = subset[predicted_column].eq("LIKELY_SENSOR_FAULT") if(predicted_column == "CLASSIFICATION") else subset[predicted_column].fillna(False).astype(bool)
            rows.append(self._metric_row(subset["TRUE_FAULT"], predicted_fault, severity))
        return pandas.DataFrame(rows)

    def per_station_metrics(self, predictions, truth_labels, predicted_column="CLASSIFICATION"):
        data = self.attach_truth(predictions, truth_labels)
        rows = []
        for station in sorted(data["STATION"].unique()):
            subset = data[data["STATION"] == station]
            predicted_fault = subset[predicted_column].eq("LIKELY_SENSOR_FAULT") if(predicted_column == "CLASSIFICATION") else subset[predicted_column].fillna(False).astype(bool)
            row = self._metric_row(subset["TRUE_FAULT"], predicted_fault, station)
            row["station"] = station
            rows.append(row)
        return pandas.DataFrame(rows)

    def bootstrap_recall_interval(self, predictions, truth_labels, iterations=500, seed=20260917):
        data = self.attach_truth(predictions, truth_labels)
        positive = data[data["TRUE_FAULT"] == 1]
        if(positive.empty):
            return {"recall_ci_low": numpy.nan, "recall_ci_high": numpy.nan}
        rng = numpy.random.default_rng(seed)
        recalls = []
        for _ in range(iterations):
            sample = positive.iloc[rng.integers(0, len(positive), len(positive))]
            recalls.append(sample["CLASSIFICATION"].eq("LIKELY_SENSOR_FAULT").mean())
        return {"recall_ci_low": float(numpy.quantile(recalls, 0.025)), "recall_ci_high": float(numpy.quantile(recalls, 0.975))}

    def _metric_row(self, truth, predicted, label):
        true_negative, false_positive, false_negative, true_positive = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
        normal_hours = true_negative + false_positive
        return {"fault_type": label, "precision": precision_score(truth, predicted, zero_division=0),
                "recall": recall_score(truth, predicted, zero_division=0),
                "f1": f1_score(truth, predicted, zero_division=0),
                "false_positive_rate": false_positive / normal_hours if(normal_hours) else numpy.nan,
                "false_fault_alerts_per_1000_normal_hours": 1000 * false_positive / normal_hours if(normal_hours) else numpy.nan,
                "true_positive": int(true_positive), "false_positive": int(false_positive),
                "false_negative": int(false_negative), "true_negative": int(true_negative)}

    def event_metrics(self, predictions, event_windows):
        if(event_windows.empty):
            return pandas.DataFrame(columns=["event_name", "event_preservation_rate", "event_false_fault_rate"])
        rows = []
        for event in event_windows.itertuples():
            selected = predictions[(predictions["TIMESTAMP"] >= event.start_timestamp) & (predictions["TIMESTAMP"] <= event.end_timestamp) & predictions["PM25"].notna()]
            if(selected.empty):
                continue
            fault_rate = selected["CLASSIFICATION"].eq("LIKELY_SENSOR_FAULT").mean()
            rows.append({"event_name": event.event_name, "evidence_status": event.evidence_status,
                         "valid_station_hours": len(selected), "event_preservation_rate": 1 - fault_rate,
                         "event_false_fault_rate": fault_rate})
        return pandas.DataFrame(rows)
