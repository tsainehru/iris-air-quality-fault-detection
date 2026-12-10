# Fault or Event? Air-Quality Sensor Fault Detection

A Python research project by Sai Nehru Tatavarthi. Unusual hourly PM2.5 readings can come from a sensor fault or a real change in the air. This project combines a station's recent history with readings from nearby stations to flag possible faults.

The study trained on 2023 data, used 2024 for model selection, and kept a five-station January to August 2026 evaluation separate. The model scored **0.497 F1** on injected faults, compared with **0.354** for the interpretable rules and **0.342** for Isolation Forest. The test uses synthetic fault labels on top of hourly station readings. Historical alerts are candidates for investigation.

![F1 scores on injected sensor faults across four methods](results/holdout-2026-f1.png)

## Explore the saved results

Use Python 3.12 and run from the repository root.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
python -m pytest -q
```

The dashboard opens with the saved aggregate results. It shows the model comparison, per-station metrics, and data quality. The tests exercise the core methods with small datasets. Six integration tests also run when their CPCB inputs are present.

## Reproduce the data pipeline

The data source is the Central Pollution Control Board (CPCB), Delhi hourly PM2.5 station exports. Historical Excel filenames follow `DELHI_<STATION>_<AGENCY>_PM25_<YEAR>_1H.xlsx` and go in `data/raw/delhi/`. The 2026 holdout CSVs follow the same naming pattern with the CSV extension and go in `data/raw/delhi_2026/`. See the [holdout manifest](results/completed_manifest.json) for the 2026 stations and period.

```sh
python import_cpcb_data.py
python screen_stations.py
python build_core_network.py
python import_cpcb_holdout_data.py
python run_final_holdout_evaluation.py
python run_holdout_baseline_audit.py
```

Run the holdout evaluation in a fresh copy with the matching exports. After the evaluation and audit, the dashboard also shows the local hourly series. The [methodology](METHODOLOGY.md) and [validation protocol](VALIDATION_PROTOCOL.md) document the earlier design and synthetic fault tests.
