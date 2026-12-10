# Validation protocol

## Purpose

The framework must not treat a documented citywide pollution episode as a sensor fault. Event windows are protected from synthetic-fault injection and are evaluated separately through Event Preservation Rate.

## Time split

- 2023 fits peer rankings and rule thresholds.
- 2024 selects the peer count and rule scale.
- 2025 remains held out. No 2025 result may be called final until the design is frozen and one pre-registered injection seed is run.

## Event windows

An event window is eligible only when an independent official source identifies the severe air-quality episode and the core dataset has at least 90 percent observed station-hours across that window. The catalog stores the source link, start and end time, and reason for the interval. These windows are not training labels for individual sensor faults.

## Synthetic-fault experiment

Each validation or test injection must be generated only outside all protected event windows. An injected episode must have observed target data, at least two available peer readings, no overlap with another injected episode at the same station, and a saved random seed and fault ledger.

## Outcomes

- Synthetic fault performance: precision, recall, F1, false-fault alerts per 1,000 normal station-hours, and metrics by fault type, severity, and station.
- Event preservation: the fraction of observed station-hours inside each protected event window not labelled `LIKELY_SENSOR_FAULT`.
- Interpretation: strong synthetic-fault results do not establish that a flagged historical observation was a confirmed hardware failure. Historical flags remain `possible sensor fault` unless independently confirmed.

## Freeze rule

Before the final 2025 evaluation, save the code version, event catalog, station-screening rule, selected peer count, rule scale, injection ranges, random seed, and a timestamped run manifest. Do not change any of these after seeing the final 2025 metrics.
