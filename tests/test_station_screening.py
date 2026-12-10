import pandas

from source.station_screening import coverage_report, peer_rankings


def test_coverage_screening_requires_threshold_in_every_year():
    timestamps = pandas.to_datetime(["2023-01-01", "2024-01-01", "2025-01-01"])
    data = pandas.DataFrame({"TIMESTAMP": timestamps, "FULL": [1.0, 1.0, 1.0], "GAPPED": [1.0, None, 1.0]})
    report = coverage_report(data, threshold=70.0)
    eligible = set(report.loc[report["core_network_eligible"], "station"])
    assert eligible == {"FULL"}


def test_peer_rankings_use_only_training_year():
    data = pandas.DataFrame({"TIMESTAMP": pandas.to_datetime(["2023-01-01", "2023-01-02", "2024-01-01", "2024-01-02"]), "A": [1.0, 2.0, 1.0, 2.0], "B": [1.0, 2.0, 2.0, 1.0], "C": [2.0, 1.0, 1.0, 2.0]})
    rankings, _ = peer_rankings(data, ["A", "B", "C"], top_count=1)
    assert rankings[rankings["target_station"] == "A"].iloc[0]["peer_station"] == "B"
