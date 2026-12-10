from pathlib import Path

import pandas

from source.feature_engineering import FeatureEngineer
from source.final_holdout_evaluation import CORE_PATH, HOLDOUT_PATH, HOLDOUT_STATIONS, HOLDOUT_YEAR, build_holdout_context, read_wide_data, train_frozen_model
from source.peer_selector import PeerSelector


AUDIT_FOLDER = Path(__file__).resolve().parent.parent / "outputs" / "analysis" / "anand_vihar_clean_alert_audit"
TARGET_STATION = "ANAND_VIHAR_DPCC"
FEATURE_COLUMNS = ["TEMPORAL_ANOMALY", "PEER_DISAGREEMENT", "EVENT_COHERENCE", "PERSISTENCE", "DRIFT_TREND", "FAULT_PROBABILITY"]


def run_anand_alert_audit(output_folder=AUDIT_FOLDER):
    output_folder = Path(output_folder)
    if(output_folder.exists() and any(output_folder.iterdir())):
        raise FileExistsError(f"Anand Vihar audit folder already contains results: {output_folder}")
    core_data = read_wide_data(CORE_PATH)
    holdout_data = read_wide_data(HOLDOUT_PATH)
    context = build_holdout_context(core_data, holdout_data)
    model, _ = train_frozen_model(core_data)
    selector = PeerSelector(context)
    peers = list(selector.get_top_peers(TARGET_STATION, 4).index)
    features = FeatureEngineer(context, selector, peer_count=4).calculate_features_for_all_stations()
    predictions = model.predict(features)
    target = predictions[(predictions["TIMESTAMP"].dt.year == HOLDOUT_YEAR) & (predictions["STATION"] == TARGET_STATION)].copy()
    raw = context[context["TIMESTAMP"].dt.year == HOLDOUT_YEAR][["TIMESTAMP", TARGET_STATION, *peers]].copy()
    raw["PEER_MEDIAN"] = raw[peers].median(axis=1, skipna=True)
    raw["VALID_PEER_COUNT"] = raw[peers].notna().sum(axis=1)
    target = target.merge(raw, on="TIMESTAMP", how="left")
    target["PM25_TO_PEER_RATIO"] = target["PM25"] / target["PEER_MEDIAN"]
    target["MONTH"] = target["TIMESTAMP"].dt.to_period("M").astype(str)
    target["HOUR"] = target["TIMESTAMP"].dt.hour
    target["IS_ALERT"] = target["CLASSIFICATION"].eq("LIKELY_SENSOR_FAULT")
    output_folder.mkdir(parents=True, exist_ok=False)
    feature_summary = target.groupby("IS_ALERT")[FEATURE_COLUMNS].median().transpose().reset_index()
    feature_summary.columns = ["feature", "normal_median", "alert_median"] if(len(feature_summary.columns) == 3) else feature_summary.columns
    monthly = target.groupby("MONTH", as_index=False).agg(valid_hours=("PM25", "count"), alerts=("IS_ALERT", "sum"), median_peer_disagreement=("PEER_DISAGREEMENT", "median"), median_pm25_to_peer_ratio=("PM25_TO_PEER_RATIO", "median"))
    monthly["alerts_per_1000_valid_hours"] = 1000 * monthly["alerts"] / monthly["valid_hours"]
    hourly = target.groupby("HOUR", as_index=False).agg(valid_hours=("PM25", "count"), alerts=("IS_ALERT", "sum"))
    hourly["alerts_per_1000_valid_hours"] = 1000 * hourly["alerts"] / hourly["valid_hours"]
    alert_rows = target[target["IS_ALERT"]].sort_values("FAULT_PROBABILITY", ascending=False)
    target.to_csv(output_folder / "anand_vihar_2026_clean_predictions.csv", index=False)
    alert_rows.head(100).to_csv(output_folder / "anand_vihar_top_100_alerts.csv", index=False)
    feature_summary.to_csv(output_folder / "anand_vihar_alert_feature_summary.csv", index=False)
    monthly.to_csv(output_folder / "anand_vihar_alerts_by_month.csv", index=False)
    hourly.to_csv(output_folder / "anand_vihar_alerts_by_hour.csv", index=False)
    summary = pandas.DataFrame([{"target_station": TARGET_STATION, "available_peers": ", ".join(peers), "valid_hours": int(target["PM25"].notna().sum()), "eligible_prediction_hours": int(target["FAULT_PROBABILITY"].notna().sum()), "alerts": int(target["IS_ALERT"].sum()), "alerts_per_1000_valid_hours": float(1000 * target["IS_ALERT"].sum() / target["PM25"].notna().sum()), "median_pm25_to_peer_ratio_alerts": float(alert_rows["PM25_TO_PEER_RATIO"].median()), "median_pm25_to_peer_ratio_normal": float(target.loc[~target["IS_ALERT"], "PM25_TO_PEER_RATIO"].median())}])
    summary.to_csv(output_folder / "anand_vihar_alert_audit_summary.csv", index=False)
    return summary, monthly, feature_summary
