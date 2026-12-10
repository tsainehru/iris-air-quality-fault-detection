from pathlib import Path
import json

import pandas

from source.baselines import BaselineSuite
from source.classifier import InterpretableQualityClassifier
from source.development_experiment import features_for_injected_year
from source.evaluator import Evaluator
from source.fault_injector import FaultInjector
from source.feature_engineering import FeatureEngineer
from source.final_holdout_evaluation import CORE_PATH, FINAL_FOLDER, FIXED_PEER_COUNT, HOLDOUT_STATIONS, HOLDOUT_YEAR, HOLDOUT_PATH, TEST_EPISODES_PER_FAULT_SEVERITY, TEST_SEED, TRAIN_YEAR, build_holdout_context, read_wide_data
from source.peer_selector import PeerSelector


AUDIT_FOLDER = FINAL_FOLDER / "supplementary_baseline_audit"
FIXED_RULE_SCALE = 1.2


def rebuild_holdout_test(core_data, holdout_data):
    context = build_holdout_context(core_data, holdout_data)
    test_data = context[context["TIMESTAMP"].dt.year == HOLDOUT_YEAR].reset_index(drop=True)
    injected_test, ledger, truth = FaultInjector(test_data).inject_random_faults(number_per_severity=TEST_EPISODES_PER_FAULT_SEVERITY, seed=TEST_SEED)
    injected_context = context.copy()
    injected_context.loc[injected_context["TIMESTAMP"].dt.year == HOLDOUT_YEAR, HOLDOUT_STATIONS] = injected_test[HOLDOUT_STATIONS].to_numpy()
    selector = PeerSelector(context)
    features = FeatureEngineer(injected_context, selector, peer_count=FIXED_PEER_COUNT).calculate_features_for_all_stations()
    return features[features["TIMESTAMP"].dt.year == HOLDOUT_YEAR].reset_index(drop=True), ledger, truth


def clean_training_features(core_data):
    training_data = core_data[core_data["TIMESTAMP"].dt.year == TRAIN_YEAR].reset_index(drop=True)
    selector = PeerSelector(training_data)
    return FeatureEngineer(training_data, selector, peer_count=FIXED_PEER_COUNT).calculate_features_for_all_stations()


def run_holdout_baseline_audit(output_folder=AUDIT_FOLDER):
    output_folder = Path(output_folder)
    if(output_folder.exists() and any(output_folder.iterdir())):
        raise FileExistsError(f"Baseline audit folder already contains results: {output_folder}")
    original_ledger_path = FINAL_FOLDER / "holdout_fault_ledger_2026.csv"
    original_results_path = FINAL_FOLDER / "holdout_2026_overall_metrics.csv"
    if(not original_ledger_path.exists() or not original_results_path.exists()):
        raise FileNotFoundError("The completed frozen holdout result files are required before baseline auditing.")
    core_data = read_wide_data(CORE_PATH)
    holdout_data = read_wide_data(HOLDOUT_PATH)
    test_features, reconstructed_ledger, test_truth = rebuild_holdout_test(core_data, holdout_data)
    original_ledger = pandas.read_csv(original_ledger_path)
    comparison_columns = ["station", "start_timestamp", "end_timestamp", "duration", "fault_type", "severity", "random_seed"]
    original_ledger["start_timestamp"] = pandas.to_datetime(original_ledger["start_timestamp"])
    original_ledger["end_timestamp"] = pandas.to_datetime(original_ledger["end_timestamp"])
    if(not original_ledger[comparison_columns].equals(reconstructed_ledger[comparison_columns])):
        raise RuntimeError("Reconstructed holdout faults do not match the frozen result ledger.")
    output_folder.mkdir(parents=True, exist_ok=False)
    training_features = clean_training_features(core_data)
    evaluator = Evaluator()
    baseline_predictions = BaselineSuite().fit(training_features).predict(test_features)
    rule_predictions = InterpretableQualityClassifier(scale=FIXED_RULE_SCALE).fit(training_features).predict(test_features)
    frozen_model_metrics = pandas.read_csv(original_results_path).iloc[0].to_dict()
    comparison = pandas.DataFrame([
        {"method": "Event-aware boosted model", **frozen_model_metrics},
        {"method": "Interpretable rule framework", **evaluator.synthetic_metrics(rule_predictions, test_truth)},
        {"method": "Isolation Forest", **evaluator.synthetic_metrics(baseline_predictions, test_truth, "ISOLATION_FOREST")},
        {"method": "Peer disagreement baseline", **evaluator.synthetic_metrics(baseline_predictions, test_truth, "SPATIOTEMPORAL_PEER")},
    ])
    comparison.to_csv(output_folder / "holdout_2026_model_comparison.csv", index=False)
    (output_folder / "audit_manifest.json").write_text(json.dumps({"purpose": "Fixed-comparator audit after completion of the frozen model run.", "model_or_threshold_tuning": "None", "fixed_rule_scale_selected_on_2024": FIXED_RULE_SCALE, "fault_ledger_reconstruction_verified": True}, indent=2), encoding="utf-8")
    return comparison
