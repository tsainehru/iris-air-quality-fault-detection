from source.event_window_audit import audit_event_windows


if(__name__ == "__main__"):
    audit = audit_event_windows()
    print(audit.to_string(index=False))
    print("Created outputs/tables/event_window_data_audit.csv")
