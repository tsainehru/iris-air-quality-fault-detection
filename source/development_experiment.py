from pathlib import Path

import numpy
import pandas
from sklearn.ensemble import HistGradientBoostingClassifier

from source.baselines import BaselineSuite
from source.classifier import InterpretableQualityClassifier
from source.config import RANDOM_SEED, TRAIN_YEAR, VALIDATION_YEAR
from source.data_loader import AirQualityDataset
from source.evaluator import Evaluator
from source.event_validator import EventRegistry
from source.fault_injector import FaultInjector
from source.feature_engineering import FeatureEngineer
from source.peer_selector import PeerSelector


DEVELOPMENT_FOLDER = Path(__file__).resolve().parent.parent / "outputs" / "development" / "core37_v3_2023_2024_only"
EPISODES_PER_FAULT_SEVERITY = 100
FEATURE_COLUMNS = ["TEMPORAL_ANOMALY", "PEER_DISAGREEMENT", "EVENT_COHERENCE", "PERSISTENCE", "DRIFT_TREND"]


class EventAwareBoostedFaultModel:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.model = HistGradientBoostingClassifier(learning_rate=0.08, max_iter=180, max_leaf_nodes=31, l2_regularization=1.0, random_state=RANDOM_SEED)

    def fit(self, features, truth):
        labelled = attach_truth(features, truth)
        eligible = labelled["PM25"].notna() & labelled["PEER_DISAGREEMENT"].notna()
        training = labelled.loc[eligible].copy()
        positive = training["TRUE_FAULT"].eq(1)
        positive_weight = float((~positive).sum() / positive.sum())
        weights = numpy.where(positive, positive_weight, 1.0)
        self.model.fit(training[FEATURE_COLUMNS], training["TRUE_FAULT"], sample_weight=weights)
        return self

    def predict(self, features):
        result = features.copy()
        eligible = result["PM25"].notna() & result["PEER_DISAGREEMENT"].notna()
        result["FAULT_PROBABILITY"] = numpy.nan
        result.loc[eligible, "FAULT_PROBABILITY"] = self.model.predict_proba(result.loc[eligible, FEATURE_COLUMNS])[:, 1]
        result["CLASSIFICATION"] = "UNCERTAIN"
        result.loc[eligible, "CLASSIFICATION"] = "NORMAL"
        result.loc[eligible & result["FAULT_PROBABILITY"].ge(self.threshold), "CLASSIFICATION"] = "LIKELY_SENSOR_FAULT"
        return result


def attach_truth(features, truth):
    labelled = features.merge(truth[["TIMESTAMP", "STATION", "TRUE_FAULT"]], on=["TIMESTAMP", "STATION"], how="left")
    labelled["TRUE_FAULT"] = labelled["TRUE_FAULT"].fillna(0).astype(int)
    return labelled


def replace_year(master_data, replacement, year):
    result = master_data.copy()
    mask = result["TIMESTAMP"].dt.year == year
    result.loc[mask, replacement.columns] = replacement.to_numpy()
    return result


def features_for_injected_year(master_data, injected_year, year, selector, peer_count):
    features = FeatureEngineer(replace_year(master_data, injected_year, year), selector, peer_count=peer_count).calculate_features_for_all_stations()
    return features[features["TIMESTAMP"].dt.year == year].reset_index(drop=True)


def inject_split(split, registry, seed):
    injector = FaultInjector(split, registry.protected_timestamps(split))
    return injector.inject_random_faults(number_per_severity=EPISODES_PER_FAULT_SEVERITY, seed=seed)


def select_threshold(model, validation_features, validation_truth, evaluator):
    rows = []
    for threshold in numpy.arange(0.15, 0.91, 0.05):
        model.threshold = float(round(threshold, 2))
        metrics = evaluator.synthetic_metrics(model.predict(validation_features), validation_truth)
        metrics["threshold"] = model.threshold
        rows.append(metrics)
    table = pandas.DataFrame(rows).sort_values(["f1", "precision", "recall"], ascending=False).reset_index(drop=True)
    return float(table.loc[0, "threshold"]), table


def rule_model_metrics(training_features, validation_features, validation_truth, evaluator):
    model = InterpretableQualityClassifier().fit(training_features)
    rows = []
    for scale in (0.8, 1.0, 1.2):
        metrics = evaluator.synthetic_metrics(model.clone_with_scale(scale).predict(validation_features), validation_truth)
        metrics["scale"] = scale
        rows.append(metrics)
    table = pandas.DataFrame(rows).sort_values(["f1", "precision", "recall"], ascending=False).reset_index(drop=True)
    return table


def run_development_experiment(output_folder=DEVELOPMENT_FOLDER):
    output_folder = Path(output_folder)
    if(output_folder.exists() and any(output_folder.iterdir())):
        raise FileExistsError(f"Development folder already contains results: {output_folder}")
    output_folder.mkdir(parents=True, exist_ok=False)
    dataset = AirQualityDataset()
    master_data = dataset.load()
    development_data = master_data[master_data["TIMESTAMP"].dt.year <= VALIDATION_YEAR].reset_index(drop=True)
    train = dataset.data_for_year(TRAIN_YEAR)
    validation = dataset.data_for_year(VALIDATION_YEAR)
    selector = PeerSelector(development_data)
    registry = EventRegistry()
    evaluator = Evaluator()
    peer_count, peer_detail, peer_summary = selector.choose_peer_count(validation)
    train_injected, train_ledger, train_truth = inject_split(train, registry, RANDOM_SEED + 11)
    validation_injected, validation_ledger, validation_truth = inject_split(validation, registry, RANDOM_SEED + 12)
    training_features = features_for_injected_year(development_data, train_injected, TRAIN_YEAR, selector, peer_count)
    validation_features = features_for_injected_year(development_data, validation_injected, VALIDATION_YEAR, selector, peer_count)
    boosted_model = EventAwareBoostedFaultModel().fit(training_features, train_truth)
    selected_threshold, threshold_table = select_threshold(boosted_model, validation_features, validation_truth, evaluator)
    boosted_model.threshold = selected_threshold
    boosted_predictions = boosted_model.predict(validation_features)
    clean_features = FeatureEngineer(development_data, selector, peer_count=peer_count).calculate_features_for_all_stations()
    clean_training_features = clean_features[clean_features["TIMESTAMP"].dt.year == TRAIN_YEAR].reset_index(drop=True)
    rule_table = rule_model_metrics(clean_training_features, validation_features, validation_truth, evaluator)
    rule_model = InterpretableQualityClassifier(scale=float(rule_table.loc[0, "scale"])).fit(clean_training_features)
    baselines = BaselineSuite().fit(clean_training_features).predict(validation_features)
    comparison = pandas.DataFrame([{"method": "Event-aware boosted model", **evaluator.synthetic_metrics(boosted_predictions, validation_truth)}, {"method": "Interpretable rule framework", **evaluator.synthetic_metrics(rule_model.predict(validation_features), validation_truth)}, {"method": "Isolation Forest", **evaluator.synthetic_metrics(baselines, validation_truth, "ISOLATION_FOREST")}, {"method": "Peer disagreement baseline", **evaluator.synthetic_metrics(baselines, validation_truth, "SPATIOTEMPORAL_PEER")}])
    clean_predictions = boosted_model.predict(clean_features)
    development_events = registry.load()
    development_events = development_events[development_events["end_timestamp"].dt.year <= VALIDATION_YEAR].reset_index(drop=True)
    event_metrics = evaluator.event_metrics(clean_predictions, development_events)
    peer_detail.to_csv(output_folder / "peer_count_station_detail_2024.csv", index=False)
    peer_summary.to_csv(output_folder / "peer_count_selection_2024.csv", index=False)
    train_ledger.to_csv(output_folder / "training_fault_ledger_2023.csv", index=False)
    validation_ledger.to_csv(output_folder / "validation_fault_ledger_2024.csv", index=False)
    threshold_table.to_csv(output_folder / "boosted_threshold_selection_2024.csv", index=False)
    rule_table.to_csv(output_folder / "rule_scale_selection_2024.csv", index=False)
    comparison.to_csv(output_folder / "development_2024_model_comparison.csv", index=False)
    evaluator.per_fault_metrics(boosted_predictions, validation_truth).to_csv(output_folder / "development_2024_boosted_per_fault_metrics.csv", index=False)
    evaluator.per_severity_metrics(boosted_predictions, validation_truth).to_csv(output_folder / "development_2024_boosted_per_severity_metrics.csv", index=False)
    event_metrics.to_csv(output_folder / "development_event_preservation_metrics.csv", index=False)
    return comparison, event_metrics, selected_threshold
