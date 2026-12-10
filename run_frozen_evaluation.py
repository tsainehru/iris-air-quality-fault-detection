from source.frozen_evaluation import RUN_FOLDER, run_frozen_evaluation


if(__name__ == "__main__"):
    comparison, event_metrics, manifest = run_frozen_evaluation()
    print(f"Completed frozen evaluation: {manifest['run_id']}")
    print(comparison[["method", "precision", "recall", "f1"]].to_string(index=False))
    print(event_metrics.to_string(index=False))
    print(RUN_FOLDER)
