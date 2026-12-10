from source.cpcb_holdout_importer import run_holdout_import


if(__name__ == "__main__"):
    long_data, hourly_data, file_report = run_holdout_import()
    print(f"Imported {len(file_report)} 2026 holdout files and {long_data['STATION'].nunique()} stations.")
    print(f"Hourly timeline: {hourly_data['TIMESTAMP'].min()} to {hourly_data['TIMESTAMP'].max()}.")
    print("Created data/processed/delhi_pm25_2026_holdout_long.csv")
    print("Created data/processed/delhi_pm25_2026_holdout_wide.csv")
    print("Created outputs/tables/cpcb_2026_holdout_import_quality_report.csv")
