from source.final_holdout_evaluation import FINAL_FOLDER, run_final_holdout_evaluation


if(__name__ == "__main__"):
    overall_metrics, station_metrics, _, _, clean_alerts = run_final_holdout_evaluation()
    print(overall_metrics.to_string(index=False))
    print(station_metrics[["station", "precision", "recall", "f1"]].to_string(index=False))
    print(clean_alerts.to_string(index=False))
    print(FINAL_FOLDER)
