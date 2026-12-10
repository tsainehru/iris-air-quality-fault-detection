# Frozen evaluation plan

Run ID: `core37_v1_20260919`

Before results are generated, this run is fixed as follows:

- Dataset: 37-station screened Delhi PM2.5 network, 2023 through 2025.
- Training: 2023 only.
- Validation and model-selection: 2024 only.
- Held-out evaluation: 2025 only.
- Peer-count candidates: 3 and 4.
- Rule-scale candidates: 0.8, 1.0, and 1.2.
- Fault types: spike, bias, drift, gain, and stuck value.
- Severity strata: low, medium, and high.
- Episodes: 100 per fault type and severity in both validation and held-out test sets, giving 1,500 injected episodes per split.
- Seeds: 20260918 for validation and 20260919 for the held-out test.
- Protected events: the three independently documented CAQM windows in `data/event_catalog.csv`.

The core dataset, catalog, station-screening table, and evaluation code are SHA-256 hashed in the pre-run manifest before results are written. Results are stored in a new folder and cannot overwrite earlier exploratory output.
