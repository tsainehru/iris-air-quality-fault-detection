from source.pipeline_readiness import run_readiness_check


if(__name__ == "__main__"):
    report, _, peer_count = run_readiness_check()
    print(f"Readiness check complete. Selected {peer_count} peers per station using 2024 only.")
    print(report.to_string(index=False))
    print("Created outputs/tables/core_network_pipeline_readiness.csv")
    print("Created outputs/tables/core_network_peer_count_selection.csv")
