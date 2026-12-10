from pathlib import Path

import pandas

from source.config import TABLE_DIR, TEST_YEAR, TRAIN_YEAR, VALIDATION_YEAR
from source.data_loader import AirQualityDataset
from source.feature_engineering import FeatureEngineer
from source.peer_selector import PeerSelector


def run_readiness_check(output_path=TABLE_DIR / "core_network_pipeline_readiness.csv"):
    dataset = AirQualityDataset()
    data = dataset.load()
    selector = PeerSelector(data)
    validation_data = dataset.data_for_year(VALIDATION_YEAR)
    peer_count, _, peer_summary = selector.choose_peer_count(validation_data)
    features = FeatureEngineer(data, selector, peer_count=peer_count).calculate_features_for_all_stations()
    rows = []
    for year in (TRAIN_YEAR, VALIDATION_YEAR, TEST_YEAR):
        year_data = data[data["TIMESTAMP"].dt.year == year]
        year_features = features[features["TIMESTAMP"].dt.year == year]
        rows.append({"year": year, "hourly_timestamps": len(year_data), "stations": len(selector.station_columns), "station_hours": len(year_features), "available_pm25_percent": float(year_features["PM25"].notna().mean() * 100), "peer_feature_available_percent": float(year_features["PEER_DISAGREEMENT"].notna().mean() * 100), "event_coherence_evaluated_percent": float(year_features["EVENT_COHERENCE"].notna().mean() * 100), "hours_with_four_or_more_stations": int((year_data[selector.station_columns].notna().sum(axis=1) >= 4).sum())})
    report = pandas.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)
    peer_summary.to_csv(output_path.parent / "core_network_peer_count_selection.csv", index=False)
    return report, peer_summary, peer_count
