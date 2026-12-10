from source.station_screening import run_screening


if(__name__ == "__main__"):
    report, rankings, _ = run_screening()
    eligible = report[report["core_network_eligible"]]
    excluded = report[~report["core_network_eligible"]]
    print(f"Core comparison network: {len(eligible)} stations.")
    print(f"Excluded for insufficient three-year coverage: {', '.join(excluded['station'])}.")
    print("Created outputs/tables/station_coverage_screening.csv")
    print("Created outputs/tables/core_network_peer_rankings_2023.csv")
    print("Created outputs/tables/core_network_correlation_matrix_2023.csv")
