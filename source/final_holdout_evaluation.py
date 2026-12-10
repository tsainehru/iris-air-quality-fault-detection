from pathlib import Path
import hashlib
import json

import pandas

from source.config import RANDOM_SEED
from source.development_experiment import EPISODES_PER_FAULT_SEVERITY, EventAwareBoostedFaultModel, features_for_injected_year, inject_split
from source.evaluator import Evaluator
from source.event_validator import EventRegistry
from source.fault_injector import FaultInjector
from source.feature_engineering import FeatureEngineer
from source.peer_selector import PeerSelector


BASE_DIR = Path(__file__).resolve().parent.parent
CORE_PATH = BASE_DIR / "data" / "processed" / "delhi_pm25_core_network.csv"
HOLDOUT_PATH = BASE_DIR / "data" / "processed" / "delhi_pm25_2026_holdout_wide.csv"
FINAL_FOLDER = BASE_DIR / "outputs" / "final_holdout" / "anand_vihar_peer_network_2026_v1"
HOLDOUT_STATIONS = ["ANAND_VIHAR_DPCC", "PATPARGANJ_DPCC", "PUNJABI_BAGH_DPCC", "ROHINI_DPCC", "WAZIRPUR_DPCC"]
TRAIN_YEAR = 2023
VALIDATION_YEAR = 2024
HOLDOUT_YEAR = 2026
FIXED_PEER_COUNT = 4
FIXED_THRESHOLD = 0.90
TEST_EPISODES_PER_FAULT_SEVERITY = 14
TEST_SEED = RANDOM_SEED + 13


def read_wide_data(path):
    data = pandas.read_csv(path)
    data["TIMESTAMP"] = pandas.to_datetime(data["TIMESTAMP"], errors="raise")
    return data.sort_values("TIMESTAMP").reset_index(drop=True)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_holdout_context(core_data, holdout_data):
    missing_core = set(HOLDOUT_STATIONS).difference(core_data.columns)
    missing_holdout = set(HOLDOUT_STATIONS).difference(holdout_data.columns)
    if(missing_core or missing_holdout):
        raise ValueError(f"Missing holdout stations. Core: {sorted(missing_core)}; 2026: {sorted(missing_holdout)}")
    history = core_data[core_data["TIMESTAMP"].dt.year <= VALIDATION_YEAR][["TIMESTAMP", *HOLDOUT_STATIONS]]
    fresh = holdout_data[holdout_data["TIMESTAMP"].dt.year == HOLDOUT_YEAR][["TIMESTAMP", *HOLDOUT_STATIONS]]
    combined = pandas.concat([history, fresh], ignore_index=True).drop_duplicates("TIMESTAMP", keep="last").set_index("TIMESTAMP")
    timeline = pandas.date_range(combined.index.min(), combined.index.max(), freq="h")
    return combined.reindex(timeline).rename_axis("TIMESTAMP").reset_index()


def train_frozen_model(core_data):
    training_data = core_data[core_data["TIMESTAMP"].dt.year == TRAIN_YEAR].reset_index(drop=True)
    selector = PeerSelector(training_data)
    injected_training, _, training_truth = inject_split(training_data, EventRegistry(), RANDOM_SEED + 11)
    training_features = features_for_injected_year(training_data, injected_training, TRAIN_YEAR, selector, FIXED_PEER_COUNT)
    model = EventAwareBoostedFaultModel(threshold=FIXED_THRESHOLD).fit(training_features, training_truth)
    return model, training_truth


def make_pre_run_manifest(core_data, holdout_data):
    return {"run_type": "single_use_external_holdout", "development_result_folder": "outputs/development/core37_v3_2023_2024_only", "training_year": TRAIN_YEAR, "validation_year": VALIDATION_YEAR, "holdout_year": HOLDOUT_YEAR, "holdout_scope": "Five-station Anand Vihar peer network", "holdout_stations": HOLDOUT_STATIONS, "fixed_peer_count": FIXED_PEER_COUNT, "fixed_threshold": FIXED_THRESHOLD, "training_injection_seed": RANDOM_SEED + 11, "holdout_injection_seed": TEST_SEED, "training_episodes_per_fault_severity": EPISODES_PER_FAULT_SEVERITY, "holdout_episodes_per_fault_severity": TEST_EPISODES_PER_FAULT_SEVERITY, "holdout_episode_density_note": "14 preserves approximately the same expected fault episodes per station as 100 episodes per severity across the original 37-station development network.", "core_data_sha256": file_sha256(CORE_PATH), "holdout_data_sha256": file_sha256(HOLDOUT_PATH), "core_rows": int(len(core_data)), "holdout_rows": int(len(holdout_data)), "holdout_start": str(holdout_data["TIMESTAMP"].min()), "holdout_end": str(holdout_data["TIMESTAMP"].max()), "no_2026_event_preservation_claim": "No independently documented 2026 event catalogue was frozen before this run; this run reports synthetic-fault detection only."}


def run_final_holdout_evaluation(output_folder=FINAL_FOLDER):
    output_folder = Path(output_folder)
    allowed_recovery_files = {"pre_run_manifest.json", "recovery_note.json"}
    existing_files = {file.name for file in output_folder.iterdir()} if(output_folder.exists()) else set()
    if(existing_files.difference(allowed_recovery_files)):
        raise FileExistsError(f"Final holdout folder already contains results: {output_folder}")
    core_data = read_wide_data(CORE_PATH)
    holdout_data = read_wide_data(HOLDOUT_PATH)
    context = build_holdout_context(core_data, holdout_data)
    output_folder.mkdir(parents=True, exist_ok=True)
    pre_run_manifest = make_pre_run_manifest(core_data, holdout_data)
    pre_run_path = output_folder / "pre_run_manifest.json"
    if(pre_run_path.exists()):
        existing_manifest = json.loads(pre_run_path.read_text(encoding="utf-8"))
        frozen_fields = ["training_year", "validation_year", "holdout_year", "holdout_stations", "fixed_peer_count", "fixed_threshold", "training_injection_seed", "holdout_injection_seed", "training_episodes_per_fault_severity", "holdout_episodes_per_fault_severity", "core_data_sha256", "holdout_data_sha256"]
        if(any(existing_manifest[field] != pre_run_manifest[field] for field in frozen_fields)):
            raise RuntimeError("Existing frozen manifest does not match this recovery run.")
        (output_folder / "recovery_note.json").write_text(json.dumps({"status": "recovered_before_predictions", "reason": "The original process ended before any prediction or result file was created.", "frozen_settings_verified": frozen_fields}, indent=2), encoding="utf-8")
    else:
        pre_run_path.write_text(json.dumps(pre_run_manifest, indent=2), encoding="utf-8")
    model, _ = train_frozen_model(core_data)
    test_data = context[context["TIMESTAMP"].dt.year == HOLDOUT_YEAR].reset_index(drop=True)
    injected_test, test_ledger, test_truth = FaultInjector(test_data).inject_random_faults(number_per_severity=TEST_EPISODES_PER_FAULT_SEVERITY, seed=TEST_SEED)
    injected_context = context.copy()
    test_mask = injected_context["TIMESTAMP"].dt.year == HOLDOUT_YEAR
    injected_context.loc[test_mask, HOLDOUT_STATIONS] = injected_test[HOLDOUT_STATIONS].to_numpy()
    local_selector = PeerSelector(context)
    test_features = FeatureEngineer(injected_context, local_selector, peer_count=FIXED_PEER_COUNT).calculate_features_for_all_stations()
    test_features = test_features[test_features["TIMESTAMP"].dt.year == HOLDOUT_YEAR].reset_index(drop=True)
    predictions = model.predict(test_features)
    evaluator = Evaluator()
    overall_metrics = pandas.DataFrame([evaluator.synthetic_metrics(predictions, test_truth)])
    station_metrics = evaluator.per_station_metrics(predictions, test_truth)
    fault_metrics = evaluator.per_fault_metrics(predictions, test_truth)
    severity_metrics = evaluator.per_severity_metrics(predictions, test_truth)
    clean_features = FeatureEngineer(context, local_selector, peer_count=FIXED_PEER_COUNT).calculate_features_for_all_stations()
    clean_predictions = model.predict(clean_features[clean_features["TIMESTAMP"].dt.year == HOLDOUT_YEAR].reset_index(drop=True))
    clean_alerts = clean_predictions.groupby("STATION", as_index=False).agg(valid_hours=("PM25", "count"), likely_fault_alerts=("CLASSIFICATION", lambda values: int(values.eq("LIKELY_SENSOR_FAULT").sum())))
    clean_alerts["likely_fault_alerts_per_1000_valid_hours"] = 1000 * clean_alerts["likely_fault_alerts"] / clean_alerts["valid_hours"]
    test_ledger.to_csv(output_folder / "holdout_fault_ledger_2026.csv", index=False)
    overall_metrics.to_csv(output_folder / "holdout_2026_overall_metrics.csv", index=False)
    station_metrics.to_csv(output_folder / "holdout_2026_station_metrics.csv", index=False)
    fault_metrics.to_csv(output_folder / "holdout_2026_fault_metrics.csv", index=False)
    severity_metrics.to_csv(output_folder / "holdout_2026_severity_metrics.csv", index=False)
    clean_alerts.to_csv(output_folder / "holdout_2026_clean_alerts.csv", index=False)
    completed_manifest = {**pre_run_manifest, "status": "completed", "injected_fault_episodes": int(len(test_ledger)), "injected_fault_hours": int(len(test_truth)), "eligible_prediction_hours": int(predictions["FAULT_PROBABILITY"].notna().sum())}
    (output_folder / "completed_manifest.json").write_text(json.dumps(completed_manifest, indent=2), encoding="utf-8")
    return overall_metrics, station_metrics, fault_metrics, severity_metrics, clean_alerts
