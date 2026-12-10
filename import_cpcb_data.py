from source.cpcb_importer import run_import


if(__name__ == "__main__"):
    long_data, hourly_data, file_report = run_import()
    print(f"Imported {len(file_report)} files and {long_data['STATION'].nunique()} stations.")
    print(f"Hourly timeline: {hourly_data['TIMESTAMP'].min()} to {hourly_data['TIMESTAMP'].max()}.")
    print("Created data/processed/delhi_pm25_hourly_long.csv")
    print("Created data/processed/delhi_pm25_hourly_wide.csv")
    print("Created outputs/tables/cpcb_import_quality_report.csv")
