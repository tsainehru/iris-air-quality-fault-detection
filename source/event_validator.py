
import pandas

from source.config import EVENT_CATALOG_PATH, EVENTS_PATH


class EventRegistry:

    def __init__(self, path=EVENT_CATALOG_PATH):
        self.path = path if(path.exists()) else EVENTS_PATH

    def load(self):
        if(not self.path.exists()):
            return pandas.DataFrame(columns=["event_id", "event_name", "start_timestamp", "end_timestamp", "evidence_source", "event_type", "notes"])
        events = pandas.read_csv(self.path)
        events["start_timestamp"] = pandas.to_datetime(events["start_timestamp"])
        events["end_timestamp"] = pandas.to_datetime(events["end_timestamp"])
        if("evidence_status" not in events.columns):
            events["evidence_status"] = events["evidence_source"].notna().map({True: "INDEPENDENTLY_DOCUMENTED", False: "PENDING_EXTERNAL_EVIDENCE"})
        return events

    def protected_timestamps(self, data):
        events = self.load()
        if(events.empty):
            return []
        protected = []
        for event in events.itertuples():
            mask = (data["TIMESTAMP"] >= event.start_timestamp) & (data["TIMESTAMP"] <= event.end_timestamp)
            protected.extend(data.loc[mask, "TIMESTAMP"].tolist())
        return protected
