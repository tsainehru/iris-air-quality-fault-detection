
import numpy
import pandas

from source.config import RANDOM_SEED, SEVERITY_LEVELS, TIMESTAMP_COLUMN


FAULT_PARAMETER_RANGES = {
    "SPIKE": {"multiplier": (2.0, 4.0), "duration": (1, 1)},
    "BIAS": {"offset": (40.0, 150.0), "duration": (3, 12)},
    "DRIFT": {"total_drift": (50.0, 200.0), "duration": (6, 24)},
    "GAIN": {"multiplier": (1.3, 2.0), "duration": (3, 12)},
    "STUCK": {"duration": (4, 12)},
}

FAULT_SEVERITY_RANGES = {
    "LOW": {"SPIKE": {"multiplier": (1.3, 1.8), "duration": (1, 1)}, "BIAS": {"offset": (20.0, 60.0), "duration": (3, 6)}, "DRIFT": {"total_drift": (25.0, 75.0), "duration": (6, 12)}, "GAIN": {"multiplier": (1.1, 1.35), "duration": (3, 6)}, "STUCK": {"duration": (4, 6)}},
    "MEDIUM": FAULT_PARAMETER_RANGES,
    "HIGH": {"SPIKE": {"multiplier": (4.0, 6.0), "duration": (1, 1)}, "BIAS": {"offset": (150.0, 250.0), "duration": (6, 12)}, "DRIFT": {"total_drift": (200.0, 300.0), "duration": (12, 24)}, "GAIN": {"multiplier": (2.0, 3.0), "duration": (6, 12)}, "STUCK": {"duration": (8, 12)}}
}


class FaultInjector:

    def __init__(self, data, protected_timestamps=None):
        self.original_data = data.copy().reset_index(drop=True)
        self.data = self.original_data.copy()
        self.station_columns = [column for column in self.data.columns if(column != TIMESTAMP_COLUMN)]
        self.protected_timestamps = set(protected_timestamps or [])
        self.fault_records = []
        self.occupied_indices = {station: set() for station in self.station_columns}

    def inject_random_faults(self, number_per_type=None, number_per_severity=None, seed=RANDOM_SEED, minimum_peer_count=2):
        rng = numpy.random.default_rng(seed)
        severity_levels = ["MEDIUM"] if(number_per_type is not None) else SEVERITY_LEVELS
        episode_count = number_per_type if(number_per_type is not None) else number_per_severity
        if(episode_count is None):
            episode_count = 100
        for severity in severity_levels:
            for fault_type in FAULT_PARAMETER_RANGES:
                for _ in range(episode_count):
                    parameters = self._sample_parameters(fault_type, severity, rng)
                    station, start_index = self._choose_location(parameters["duration"], rng, minimum_peer_count)
                    self._apply_fault(fault_type, station, start_index, parameters, severity, seed)
        return self.data.copy(), self.get_fault_records(), self.get_truth_labels()

    def _sample_parameters(self, fault_type, severity, rng):
        ranges = FAULT_SEVERITY_RANGES[severity][fault_type]
        duration_low, duration_high = ranges["duration"]
        parameters = {"duration": int(rng.integers(duration_low, duration_high + 1))}
        if("multiplier" in ranges):
            parameters["multiplier"] = float(rng.uniform(*ranges["multiplier"]))
        if("offset" in ranges):
            parameters["offset"] = float(rng.uniform(*ranges["offset"]))
        if("total_drift" in ranges):
            parameters["total_drift"] = float(rng.uniform(*ranges["total_drift"]))
        return parameters

    def _choose_location(self, duration, rng, minimum_peer_count):
        for _ in range(10000):
            station = str(rng.choice(self.station_columns))
            start_index = int(rng.integers(0, len(self.data) - duration + 1))
            if(self._is_eligible(station, start_index, duration, minimum_peer_count)):
                return station, start_index
        raise RuntimeError("No valid non-overlapping location found after 10,000 attempts.")

    def _is_eligible(self, station, start_index, duration, minimum_peer_count):
        end_index = start_index + duration
        indices = range(start_index, end_index)
        if(any(index in self.occupied_indices[station] for index in indices)):
            return False
        window = self.original_data.loc[start_index:end_index - 1]
        if(not window[station].notna().all()):
            return False
        if(any(timestamp in self.protected_timestamps for timestamp in window[TIMESTAMP_COLUMN])):
            return False
        peers = [candidate for candidate in self.station_columns if candidate != station]
        return bool((window[peers].notna().sum(axis=1) >= minimum_peer_count).all())

    def _apply_fault(self, fault_type, station, start_index, parameters, severity, seed):
        duration = parameters["duration"]
        end_index = start_index + duration
        original = self.original_data.loc[start_index:end_index - 1, station].to_numpy(dtype=float)
        if(fault_type == "SPIKE"):
            injected = original * parameters["multiplier"]
        elif(fault_type == "BIAS"):
            injected = original + parameters["offset"]
        elif(fault_type == "DRIFT"):
            injected = original + numpy.linspace(0.0, parameters["total_drift"], duration)
        elif(fault_type == "GAIN"):
            injected = original * parameters["multiplier"]
        elif(fault_type == "STUCK"):
            injected = numpy.repeat(original[0], duration)
        else:
            raise ValueError(f"Unsupported fault type: {fault_type}")
        self.data.loc[start_index:end_index - 1, station] = injected
        self.occupied_indices[station].update(range(start_index, end_index))
        self.fault_records.append({
            "station": station, "start_index": start_index, "end_index": end_index - 1,
            "start_timestamp": self.data.loc[start_index, TIMESTAMP_COLUMN],
            "end_timestamp": self.data.loc[end_index - 1, TIMESTAMP_COLUMN], "duration": duration,
            "fault_type": fault_type, "severity": severity, "random_seed": seed,
            "parameters": str({key: value for key, value in parameters.items() if key != "duration"}),
            "original_values": str(original.tolist()), "injected_values": str(injected.tolist()),
        })

    def get_fault_records(self):
        return pandas.DataFrame(self.fault_records)

    def get_truth_labels(self):
        rows = []
        for record in self.fault_records:
            for index in range(record["start_index"], record["end_index"] + 1):
                rows.append({"TIMESTAMP": self.data.loc[index, TIMESTAMP_COLUMN],
                             "STATION": record["station"], "TRUE_FAULT": 1,
                             "FAULT_TYPE": record["fault_type"], "SEVERITY": record["severity"]})
        return pandas.DataFrame(rows)
