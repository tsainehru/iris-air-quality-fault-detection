
import argparse
import json

import pandas

from source.baselines import BaselineSuite
from source.classifier import InterpretableQualityClassifier
from source.config import EPISODES_PER_FAULT_SEVERITY, FIGURE_DIR, OUTPUT_DIR, RANDOM_SEED, RESULT_DIR, TABLE_DIR, TEST_YEAR, TRAIN_YEAR, VALIDATION_YEAR
from source.data_loader import AirQualityDataset
from source.data_validator import DataValidator
from source.evaluator import Evaluator
from source.event_validator import EventRegistry
from source.fault_injector import FaultInjector
from source.feature_engineering import FeatureEngineer
from source.peer_selector import PeerSelector
from source.visualization import PlotFactory


def prepare_output_directories():
    for directory in (OUTPUT_DIR, FIGURE_DIR, TABLE_DIR, RESULT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def replace_year(master_data, replacement, year):
    result = master_data.copy()
    mask = result["TIMESTAMP"].dt.year == year
    result.loc[mask, replacement.columns] = replacement.to_numpy()
    return result


def calculate_features(data, peer_selector, peer_count):
    return FeatureEngineer(data, peer_selector, peer_count=peer_count).calculate_features_for_all_stations()


def features_for_injected_year(master_data, injected_year, year, peer_selector, peer_count):
    combined = replace_year(master_data, injected_year, year)
    features = calculate_features(combined, peer_selector, peer_count)
    return features[features["TIMESTAMP"].dt.year == year].reset_index(drop=True)


def inject_split(split, registry, episodes_per_severity, seed):
    injector = FaultInjector(split, registry.protected_timestamps(split))
    return injector.inject_random_faults(number_per_severity=episodes_per_severity, seed=seed)


def prediction_metrics(evaluator, predictions, truth, name, column="CLASSIFICATION"):
    row = evaluator.synthetic_metrics(predictions, truth, column)
    row["method"] = name
    return row


def run_ablation(training_features, validation_features, validation_truth, evaluator, scale):
    stages = [("1. Temporal anomaly", {"temporal"}), ("2. + peer disagreement", {"temporal", "peer"}), ("3. + event coherence", {"temporal", "peer", "coherence"}), ("4. + persistence", {"temporal", "peer", "coherence", "persistence"}), ("5. + drift trend", {"temporal", "peer", "coherence", "persistence", "drift"})]
    rows = []
    for label, components in stages:
        model = InterpretableQualityClassifier(scale=scale, enabled_components=components).fit(training_features)
        metrics = evaluator.synthetic_metrics(model.predict(validation_features), validation_truth)
        metrics["ablation"] = label
        rows.append(metrics)
    return pandas.DataFrame(rows)


def main(episodes_per_severity=EPISODES_PER_FAULT_SEVERITY):
    prepare_output_directories()
    dataset = AirQualityDataset()
    master_data = dataset.load()
    train, validation, test = dataset.split_by_year()
    validator = DataValidator(master_data)
    peer_selector = PeerSelector(master_data)
    peer_count, peer_detail, peer_summary = peer_selector.choose_peer_count(validation)
    registry = EventRegistry()
    evaluator = Evaluator()
    plots = PlotFactory()

    clean_features = calculate_features(master_data, peer_selector, peer_count)
    training_features = clean_features[clean_features["TIMESTAMP"].dt.year == TRAIN_YEAR].reset_index(drop=True)
    validation_injected, validation_ledger, validation_truth = inject_split(validation, registry, episodes_per_severity, RANDOM_SEED + 1)
    validation_features = features_for_injected_year(master_data, validation_injected, VALIDATION_YEAR, peer_selector, peer_count)
    initial_model = InterpretableQualityClassifier().fit(training_features)
    scale_rows = []
    for scale in (0.8, 1.0, 1.2):
        metrics = evaluator.synthetic_metrics(initial_model.clone_with_scale(scale).predict(validation_features), validation_truth)
        metrics["scale"] = scale
        scale_rows.append(metrics)
    scale_table = pandas.DataFrame(scale_rows).sort_values(["f1", "recall"], ascending=False)
    selected_scale = float(scale_table.iloc[0]["scale"])
    proposed_model = initial_model.clone_with_scale(selected_scale)
    ablation = run_ablation(training_features, validation_features, validation_truth, evaluator, selected_scale)

    test_injected, test_ledger, test_truth = inject_split(test, registry, episodes_per_severity, RANDOM_SEED + 2)
    test_features = features_for_injected_year(master_data, test_injected, TEST_YEAR, peer_selector, peer_count)
    proposed_predictions = proposed_model.predict(test_features)
    baseline_suite = BaselineSuite().fit(training_features)
    baseline_predictions = baseline_suite.predict(test_features)

    comparison_rows = [prediction_metrics(evaluator, proposed_predictions, test_truth, "Proposed framework")]
    for column, name in [("IQR", "IQR rule"), ("HAMPEL_MAD", "Rolling Hampel/MAD"), ("ISOLATION_FOREST", "Isolation Forest"), ("SPATIOTEMPORAL_PEER", "Peer disagreement baseline")]:
        comparison_rows.append(prediction_metrics(evaluator, baseline_predictions, test_truth, name, column))
    comparison = pandas.DataFrame(comparison_rows)
    per_fault = evaluator.per_fault_metrics(proposed_predictions, test_truth)
    per_severity = evaluator.per_severity_metrics(proposed_predictions, test_truth)
    per_station = evaluator.per_station_metrics(proposed_predictions, test_truth)
    recall_interval = pandas.DataFrame([evaluator.bootstrap_recall_interval(proposed_predictions, test_truth)])
    raw_predictions = proposed_model.predict(clean_features)
    provisional_events = evaluator.event_metrics(raw_predictions, registry.load())

    peer_selector.calculate_correlation_matrix().to_csv(TABLE_DIR / "training_correlation_matrix.csv")
    peer_detail.to_csv(TABLE_DIR / "peer_count_station_detail_2024.csv", index=False)
    peer_summary.to_csv(TABLE_DIR / "peer_count_selection_2024.csv", index=False)
    pandas.DataFrame({"station": validator.completeness_by_station().index, "completeness_percent": validator.completeness_by_station().values}).to_csv(TABLE_DIR / "overall_completeness.csv", index=False)
    validation_ledger.to_csv(RESULT_DIR / "validation_fault_ledger.csv", index=False)
    test_ledger.to_csv(RESULT_DIR / "test_fault_ledger.csv", index=False)
    validation_truth.to_csv(RESULT_DIR / "validation_fault_truth.csv", index=False)
    test_truth.to_csv(RESULT_DIR / "test_fault_truth.csv", index=False)
    validation_features.to_csv(RESULT_DIR / "validation_injected_features.csv", index=False)
    test_features.to_csv(RESULT_DIR / "test_injected_features.csv", index=False)
    raw_predictions.to_csv(RESULT_DIR / "frozen_raw_observation_predictions.csv", index=False)
    proposed_predictions.to_csv(RESULT_DIR / "test_proposed_predictions.csv", index=False)
    comparison.to_csv(TABLE_DIR / "locked_test_baseline_comparison.csv", index=False)
    per_fault.to_csv(TABLE_DIR / "locked_test_per_fault_metrics.csv", index=False)
    per_severity.to_csv(TABLE_DIR / "locked_test_per_severity_metrics.csv", index=False)
    per_station.to_csv(TABLE_DIR / "locked_test_per_station_metrics.csv", index=False)
    recall_interval.to_csv(TABLE_DIR / "locked_test_recall_bootstrap_interval.csv", index=False)
    ablation.to_csv(TABLE_DIR / "validation_ablation.csv", index=False)
    provisional_events.to_csv(TABLE_DIR / "provisional_event_preservation.csv", index=False)
    scale_table.to_csv(TABLE_DIR / "validation_rule_scale_selection.csv", index=False)
    with open(RESULT_DIR / "frozen_configuration.json", "w", encoding="utf-8") as output_file:
        json.dump({"peer_count_selected_on_2024": peer_count, "rule_scale_selected_on_2024": selected_scale, "rule_thresholds_fitted_on_2023": proposed_model.saveable_thresholds(), "random_seed": RANDOM_SEED, "episodes_per_fault_severity": episodes_per_severity}, output_file, indent=2)

    plots.correlation_matrix(peer_selector.calculate_correlation_matrix())
    plots.event_timeseries(master_data, pandas.Timestamp("2023-11-12 12:00"), pandas.Timestamp("2023-11-13 12:00"), "diwali_2023_feasibility_window.png", "Diwali 2023 feasibility window (provisional)")
    plots.comparison_bars(comparison, "f1", "locked_test_f1_comparison.png", "Synthetic-fault F1: locked 2025 test")
    plots.comparison_bars(comparison, "recall", "locked_test_recall_comparison.png", "Synthetic-fault recall: locked 2025 test")
    plots.ablation(ablation)

    print("Experiment complete.")
    print(f"Selected {peer_count} peers on 2024 and rule scale {selected_scale} on 2024.")
    print(comparison[["method", "precision", "recall", "f1"]].to_string(index=False))
    return comparison


if(__name__ == "__main__"):
    parser = argparse.ArgumentParser(description="Run the CAAQMS quality-control experiment.")
    parser.add_argument("--episodes-per-severity", type=int, default=EPISODES_PER_FAULT_SEVERITY)
    arguments = parser.parse_args()
    main(arguments.episodes_per_severity)
