from source.core_network_builder import build_core_network


if(__name__ == "__main__"):
    data, stations = build_core_network()
    print(f"Created the core dataset with {len(stations)} stations and {len(data)} hourly timestamps.")
    print("Created data/processed/delhi_pm25_core_network.csv")
