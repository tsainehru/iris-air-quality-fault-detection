import hashlib
import json
from pathlib import Path

import pandas

from source.baselines import BaselineSuite
from source.classifier import InterpretableQualityClassifier
from source.config import DATA_PATH, RANDOM_SEED, TEST_YEAR, TRAIN_YEAR, VALIDATION_YEAR
from source.data_loader import AirQualityDataset
from source.evaluator import Evaluator
from source.event_validator import EventRegistry
from source.fault_injector import FaultInjector
from source.feature_engineering import FeatureEngineer
from source.peer_selector import PeerSelector


RUN_ID = "core37_v1_20260919"
RUN_FOLDER = Path(__file__).resolve().parent.parent / "outputs" / "runs" / RUN_ID
EPISODES_PER_FAULT_SEVERITY = 100


def file_hash(file_path):
    return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def replace_year(master_data, replacement, year):
    result = master_data.copy()
    mask = result["TIMESTAMP"].dt.year == year
    result.loc[mask, replacement.columns] = replacement.to_numpy()
    return result


def calculate_features(data, peer_selector, peer_count):
    return FeatureEngineer(data, peer_selector, peer_count=peer_count).calculate_features_for_all_stations()


def injected_year_features(master_data, injected_year, year, peer_selector, peer_count):
    features = calculate_features(replace_year(master_data, injected_year, year), peer_selector, peer_count)
    return features[features["TIMESTAMP"].dt.year == year].reset_index(drop=True)


def inject_split(split, registry, episodes_per_severity, seed):
    injector = FaultInjector(split, registry.protected_timestamps(split))
    return injector.inject_random_faults(number_per_severity=episodes_per_severity, seed=seed)


def synthetic_metric(evaluator, predictions, truth, name, column="CLASSIFICATION"):
    row = evaluator.synthetic_metrics(predictions, truth, column)
    row["method"] = name
    return row


def choose_scale(training_features, validation_features, validation_truth, evaluator):
    base_model = InterpretableQualityClassifier().fit(training_features)
    rows = []
    for scale in (0.8, 1.0, 1.2):
        metrics = evaluator.synthetic_metrics(base_model.clone_with_scale(scale).predict(validation_features), validation_truth)
        metrics["scale"] = scale
        rows.append(metrics)
    table = pandas.DataFrame(rows).sort_values(["f1", "recall", "precision"], ascending=False).reset_index(drop=True)
    return float(table.loc[0, "scale"]), table, base_model


def pre_run_manifest(run_folder):
    project_folder = Path(__file__).resolve().parent.parent
    files = {"core_dataset": DATA_PATH, "event_catalog": project_folder / "data" / "event_catalog.csv", "station_screening": project_folder / "outputs" / "tables" / "station_coverage_screening.csv", "frozen_evaluation_code": Path(__file__)}
    manifest = {"run_id": RUN_ID, "status": "PRE_REGISTERED_BEFORE_RESULTS", "dataset_path": str(DATA_PATH), "dataset_hash": file_hash(DATA_PATH), "source_hashes": {name: file_hash(path) for name, path in files.items()}, "training_year": TRAIN_YEAR, "validation_year": VALIDATION_YEAR, "held_out_test_year": TEST_YEAR, "random_seed": RANDOM_SEED, "validation_seed": RANDOM_SEED + 1, "test_seed": RANDOM_SEED + 2, "episodes_per_fault_severity": EPISODES_PER_FAULT_SEVERITY, "fault_types": ["SPIKE", "BIAS", "DRIFT", "GAIN", "STUCK"], "severity_levels": ["LOW", "MEDIUM", "HIGH"], "scale_candidates": [0.8, 1.0, 1.2], "event_coverage_requirement_percent": 90.0, "test_result_interpretation": "Synthetic-fault performance does not confirm historical hardware failures."}
    with open(run_folder / "pre_run_manifest.json", "w", encoding="utf-8") as output_file:
        json.dump(manifest, output_file, indent=2)
    return manifest


def run_frozen_evaluation(run_folder=RUN_FOLDER):
    run_folder = Path(run_folder)
    if(run_folder.exists() and any(run_folder.iterdir())):
        raise FileExistsError(f"Run folder already contains results: {run_folder}")
    run_folder.mkdir(parents=True, exist_ok=False)
    manifest = pre_run_manifest(run_folder)
    dataset = AirQualityDataset()
    master_data = dataset.load()
    train, validation, test = dataset.split_by_year()
    selector = PeerSelector(master_data)
    registry = EventRegistry()
    evaluator = Evaluator()
    peer_count, peer_detail, peer_summary = selector.choose_peer_count(validation)
    clean_features = calculate_features(master_data, selector, peer_count)
    training_features = clean_features[clean_features["TIMESTAMP"].dt.year == TRAIN_YEAR].reset_index(drop=True)
    validation_injected, validation_ledger, validation_truth = inject_split(validation, registry, EPISODES_PER_FAULT_SEVERITY, RANDOM_SEED + 1)
    validation_features = injected_year_features(master_data, validation_injected, VALIDATION_YEAR, selector, peer_count)
    selected_scale, scale_table, base_model = choose_scale(training_features, validation_features, validation_truth, evaluator)
    model = base_model.clone_with_scale(selected_scale)
    test_injected, test_ledger, test_truth = inject_split(test, registry, EPISODES_PER_FAULT_SEVERITY, RANDOM_SEED + 2)
    test_features = injected_year_features(master_data, test_injected, TEST_YEAR, selector, peer_count)
    proposed_predictions = model.predict(test_features)
    baselines = BaselineSuite().fit(training_features).predict(test_features)
    comparison_rows = [synthetic_metric(evaluator, proposed_predictions, test_truth, "Proposed framework")]
    for column, name in (("IQR", "IQR rule"), ("HAMPEL_MAD", "Rolling Hampel/MAD"), ("ISOLATION_FOREST", "Isolation Forest"), ("SPATIOTEMPORAL_PEER", "Peer disagreement baseline")):
        comparison_rows.append(synthetic_metric(evaluator, baselines, test_truth, name, column))
    comparison = pandas.DataFrame(comparison_rows)
    raw_predictions = model.predict(clean_features)
    event_metrics = evaluator.event_metrics(raw_predictions, registry.load())
    peer_detail.to_csv(run_folder / "validation_peer_count_station_detail.csv", index=False)
    peer_summary.to_csv(run_folder / "validation_peer_count_selection.csv", index=False)
    scale_table.to_csv(run_folder / "validation_rule_scale_selection.csv", index=False)
    validation_ledger.to_csv(run_folder / "validation_fault_ledger.csv", index=False)
    test_ledger.to_csv(run_folder / "test_fault_ledger.csv", index=False)
    test_truth.to_csv(run_folder / "test_fault_truth.csv", index=False)
    comparison.to_csv(run_folder / "held_out_2025_synthetic_metrics.csv", index=False)
    evaluator.per_fault_metrics(proposed_predictions, test_truth).to_csv(run_folder / "held_out_2025_per_fault_metrics.csv", index=False)
    evaluator.per_severity_metrics(proposed_predictions, test_truth).to_csv(run_folder / "held_out_2025_per_severity_metrics.csv", index=False)
    evaluator.per_station_metrics(proposed_predictions, test_truth).to_csv(run_folder / "held_out_2025_per_station_metrics.csv", index=False)
    pandas.DataFrame([evaluator.bootstrap_recall_interval(proposed_predictions, test_truth)]).to_csv(run_folder / "held_out_2025_recall_interval.csv", index=False)
    event_metrics.to_csv(run_folder / "event_preservation_metrics.csv", index=False)
    manifest["status"] = "COMPLETED"
    manifest["peer_count_selected_on_2024"] = peer_count
    manifest["rule_scale_selected_on_2024"] = selected_scale
    manifest["rule_thresholds_fitted_on_2023"] = model.saveable_thresholds()
    with open(run_folder / "completed_manifest.json", "w", encoding="utf-8") as output_file:
        json.dump(manifest, output_file, indent=2)
    return comparison, event_metrics, manifest
