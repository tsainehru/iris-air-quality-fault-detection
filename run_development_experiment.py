from source.development_experiment import DEVELOPMENT_FOLDER, run_development_experiment


if(__name__ == "__main__"):
    comparison, event_metrics, threshold = run_development_experiment()
    print(f"Selected boosted-model threshold on 2024: {threshold}")
    print(comparison[["method", "precision", "recall", "f1"]].to_string(index=False))
    print(event_metrics.to_string(index=False))
    print(DEVELOPMENT_FOLDER)
