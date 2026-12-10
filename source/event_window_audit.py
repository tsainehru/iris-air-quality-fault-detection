from pathlib import Path

import pandas

from source.config import DATA_PATH, TABLE_DIR, TIMESTAMP_COLUMN
from source.event_validator import EventRegistry


MINIMUM_EVENT_COVERAGE_PERCENT = 90.0


def audit_event_windows(data_path=DATA_PATH, output_path=TABLE_DIR / "event_window_data_audit.csv"):
    data = pandas.read_csv(data_path)
    data[TIMESTAMP_COLUMN] = pandas.to_datetime(data[TIMESTAMP_COLUMN], errors="raise")
    stations = [column for column in data.columns if(column != TIMESTAMP_COLUMN)]
    events = EventRegistry().load()
    required_columns = {"evidence_url", "evidence_status"}
    if(not required_columns.issubset(events.columns)):
        raise ValueError("Event catalog must include evidence_url and evidence_status.")
    rows = []
    for event in events.itertuples():
        selected = data[(data[TIMESTAMP_COLUMN] >= event.start_timestamp) & (data[TIMESTAMP_COLUMN] <= event.end_timestamp)]
        observed_station_hours = int(selected[stations].notna().sum().sum())
        expected_station_hours = int(len(selected) * len(stations))
        coverage_percent = 100 * observed_station_hours / expected_station_hours if(expected_station_hours) else 0.0
        documented = event.evidence_status == "INDEPENDENTLY_DOCUMENTED" and isinstance(event.evidence_url, str) and event.evidence_url.startswith("https://")
        rows.append({"event_id": event.event_id, "event_name": event.event_name, "start_timestamp": event.start_timestamp, "end_timestamp": event.end_timestamp, "event_hours": len(selected), "observed_station_hours": observed_station_hours, "expected_station_hours": expected_station_hours, "data_coverage_percent": coverage_percent, "independently_documented": documented, "eligible_for_event_preservation_metric": documented and coverage_percent >= MINIMUM_EVENT_COVERAGE_PERCENT})
    audit = pandas.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output_path, index=False)
    return audit
