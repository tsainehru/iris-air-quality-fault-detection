from source.anand_alert_audit import AUDIT_FOLDER, run_anand_alert_audit


if(__name__ == "__main__"):
    summary, monthly, feature_summary = run_anand_alert_audit()
    print(summary.to_string(index=False))
    print(monthly.to_string(index=False))
    print(feature_summary.to_string(index=False))
    print(AUDIT_FOLDER)
