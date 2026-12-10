from source.holdout_baseline_audit import AUDIT_FOLDER, run_holdout_baseline_audit


if(__name__ == "__main__"):
    comparison = run_holdout_baseline_audit()
    print(comparison[["method", "precision", "recall", "f1"]].to_string(index=False))
    print(AUDIT_FOLDER)
