
from pathlib import Path

import pandas
import streamlit

from source.config import RESULT_DIR, TABLE_DIR


BASE_DIR = Path(__file__).resolve().parent
FINAL_FOLDER = BASE_DIR / "outputs" / "final_holdout" / "anand_vihar_peer_network_2026_v1"
AUDIT_FOLDER = FINAL_FOLDER / "supplementary_baseline_audit"
HOLDOUT_PATH = BASE_DIR / "data" / "processed" / "delhi_pm25_2026_holdout_wide.csv"
QUALITY_REPORT_PATH = BASE_DIR / "outputs" / "tables" / "cpcb_2026_holdout_import_quality_report.csv"
PORTFOLIO_RESULTS = BASE_DIR / "results"


def read_csv(name, directory):
    path = Path(directory) / name
    if(not path.exists()):
        streamlit.error("Run `python main.py` first so the frozen research outputs exist.")
        streamlit.stop()
    return pandas.read_csv(path, parse_dates=["TIMESTAMP"] if("prediction" in name) else None)


def observation_explorer(predictions):
    streamlit.subheader("Observation Explorer")
    station = streamlit.selectbox("Station", sorted(predictions["STATION"].unique()))
    subset = predictions[predictions["STATION"] == station].copy()
    date = streamlit.date_input("Date", subset["TIMESTAMP"].dt.date.min())
    hour = streamlit.selectbox("Hour", list(range(24)))
    timestamp = pandas.Timestamp(date) + pandas.Timedelta(hours=hour)
    selected = subset[subset["TIMESTAMP"] == timestamp]
    if(selected.empty):
        streamlit.info("No row is available at this hour.")
        return
    row = selected.iloc[0]
    streamlit.metric("PM2.5 (µg/m³)", "Missing" if(pandas.isna(row["PM25"])) else f"{row['PM25']:.1f}")
    streamlit.markdown(f"### {row['CLASSIFICATION']}")
    display = row[["TEMPORAL_ANOMALY", "PEER_DISAGREEMENT", "EVENT_COHERENCE", "PERSISTENCE", "DRIFT_TREND"]]
    streamlit.dataframe(display.rename({"TEMPORAL_ANOMALY": "Temporal anomaly", "PEER_DISAGREEMENT": "Peer disagreement", "EVENT_COHERENCE": "Event coherence", "PERSISTENCE": "Persistence", "DRIFT_TREND": "Drift trend"}).to_frame("Value"))
    nearby = subset[(subset["TIMESTAMP"] >= timestamp - pandas.Timedelta(hours=24)) & (subset["TIMESTAMP"] <= timestamp + pandas.Timedelta(hours=24))]
    streamlit.line_chart(nearby.set_index("TIMESTAMP")[["PM25"]])


def event_explorer(predictions):
    streamlit.subheader("Event Explorer")
    events_path = Path("data") / "event_windows.csv"
    if(not events_path.exists()):
        streamlit.info("Add independently documented event windows to data/event_windows.csv.")
        return
    events = pandas.read_csv(events_path, parse_dates=["start_timestamp", "end_timestamp"])
    event_name = streamlit.selectbox("Event", events["event_name"])
    event = events[events["event_name"] == event_name].iloc[0]
    selected = predictions[(predictions["TIMESTAMP"] >= event["start_timestamp"]) & (predictions["TIMESTAMP"] <= event["end_timestamp"])]
    streamlit.caption(f"Evidence status: {event['evidence_status']}")
    streamlit.line_chart(selected.pivot(index="TIMESTAMP", columns="STATION", values="PM25"))
    streamlit.dataframe(selected[["TIMESTAMP", "STATION", "PM25", "CLASSIFICATION"]])


def research_results():
    streamlit.subheader("Research Results")
    for title, filename in [("Locked test baseline comparison", "locked_test_baseline_comparison.csv"), ("Per-fault performance", "locked_test_per_fault_metrics.csv"), ("Per-severity performance", "locked_test_per_severity_metrics.csv"), ("Validation ablation", "validation_ablation.csv"), ("Event preservation", "provisional_event_preservation.csv")]:
        streamlit.markdown(f"#### {title}")
        streamlit.dataframe(read_csv(filename, TABLE_DIR), width="stretch")


@streamlit.cache_data
def load_final_dashboard_data():
    required = [AUDIT_FOLDER / "holdout_2026_model_comparison.csv", FINAL_FOLDER / "holdout_2026_station_metrics.csv", FINAL_FOLDER / "holdout_2026_clean_alerts.csv", QUALITY_REPORT_PATH]
    using_saved_results = any(not path.exists() for path in required)
    if(using_saved_results):
        required = [PORTFOLIO_RESULTS / path.name for path in required]
    if(any(not path.exists() for path in required)):
        streamlit.error("Evaluation summaries are missing. Restore the bundled results or run the CPCB evaluation.")
        streamlit.stop()
    comparison = pandas.read_csv(required[0])
    station_metrics = pandas.read_csv(required[1])
    clean_alerts = pandas.read_csv(required[2])
    holdout = pandas.read_csv(HOLDOUT_PATH, parse_dates=["TIMESTAMP"]) if(not using_saved_results and HOLDOUT_PATH.exists()) else None
    quality_report = pandas.read_csv(required[3])
    return comparison, station_metrics, clean_alerts, holdout, quality_report


def apply_dashboard_style():
    style = ("<style>"
             ".stApp {background: #f7f8fa; color: #1f2933;}"
             ".block-container {max-width: 1180px; padding-top: 3.4rem; padding-bottom: 3rem;}"
             ".study-label {font-size: 0.74rem; font-weight: 700; letter-spacing: 0.09em; color: #51606f; text-transform: uppercase; margin-bottom: 0.25rem;}"
             ".study-title {font-size: 2.35rem; line-height: 1.05; font-weight: 700; letter-spacing: -0.035em; color: #172b4d; margin-bottom: 0.35rem;}"
             ".study-subtitle {font-size: 1rem; color: #52616b; max-width: 760px; margin-bottom: 1.2rem;}"
             ".note-box {background: #ffffff; border: 1px solid #dfe4ea; border-left: 4px solid #315d8c; border-radius: 5px; padding: 0.85rem 1rem; color: #334155; margin: 0.65rem 0 1.15rem 0;}"
             ".section-note {font-size: 0.91rem; color: #5a6772; margin-top: -0.3rem; margin-bottom: 0.7rem;}"
             "div[data-testid=\"stMetric\"] {background: #ffffff; border: 1px solid #e1e6eb; border-radius: 5px; padding: 0.55rem 0.75rem;}"
             "div[data-testid=\"stMetric\"] label {color: #52616b !important;}"
             "div[data-testid=\"stMetricValue\"] {color: #172b4d !important;}"
             ".stTabs [data-baseweb=\"tab-list\"] {gap: 1.25rem; border-bottom: 1px solid #dfe4ea;}"
             ".stTabs [data-baseweb=\"tab\"] {height: 42px; padding: 0 0.1rem; color: #52616b; font-weight: 600;}"
             ".stTabs [aria-selected=\"true\"] {color: #1f4f7a; border-bottom-color: #1f4f7a;}"
             "</style>")
    streamlit.markdown(style, unsafe_allow_html=True)


def final_dashboard():
    comparison, station_metrics, clean_alerts, holdout, quality_report = load_final_dashboard_data()
    streamlit.markdown("<div class='study-label'>IRIS research dashboard</div>", unsafe_allow_html=True)
    streamlit.markdown("<div class='study-title'>Fault or Event?</div>", unsafe_allow_html=True)
    streamlit.markdown("<div class='study-subtitle'>Checking whether unusual PM2.5 readings look like a sensor problem or a real local air-quality change.</div>", unsafe_allow_html=True)
    overview, results, stations, data = streamlit.tabs(["Study overview", "2026 results", "Station check", "Data record"])
    with overview:
        boosted = comparison[comparison["method"] == "Event-aware boosted model"].iloc[0]
        rules = comparison[comparison["method"] == "Interpretable rule framework"].iloc[0]
        first, second, third, fourth = streamlit.columns(4)
        first.metric("2026 F1 score", f"{boosted['f1']:.3f}")
        second.metric("Improvement over rules", f"{boosted['f1'] - rules['f1']:+.3f}")
        third.metric("Stations tested", f"{len(station_metrics)}")
        fourth.metric("Usable readings", f"{int(quality_report['valid_pm25_hours'].sum()):,}")
        streamlit.markdown("<div class='note-box'><strong>What this shows:</strong> the model was trained on 2023, configured on 2024, and evaluated once on fresh January–August 2026 CPCB data. It identifies injected sensor-fault patterns; it does not prove a real station has failed.</div>", unsafe_allow_html=True)
        streamlit.subheader("Study question")
        streamlit.write("Can a quality-control model separate likely PM2.5 sensor faults from real air-pollution changes by combining local history with agreement among nearby stations?")
        streamlit.subheader("2026 data used")
        display_report = quality_report[["station", "rows_read", "valid_pm25_hours", "missing_pm25_hours"]].rename(columns={"station": "Station", "rows_read": "Hours downloaded", "valid_pm25_hours": "Usable PM2.5 hours", "missing_pm25_hours": "Missing PM2.5 hours"})
        streamlit.dataframe(display_report, hide_index=True, width="stretch")
    with results:
        streamlit.subheader("Final 2026 comparison")
        streamlit.markdown("<div class='section-note'>Each method was evaluated against the same fixed synthetic-fault ledger. No settings were changed after the 2026 data were introduced.</div>", unsafe_allow_html=True)
        chart_data = comparison[["method", "f1"]].sort_values("f1", ascending=True).set_index("method")
        streamlit.bar_chart(chart_data, color="#315d8c", height=310)
        display_comparison = comparison[["method", "precision", "recall", "f1", "false_fault_alerts_per_1000_normal_hours"]].copy()
        display_comparison.columns = ["Method", "Precision", "Recall", "F1", "False alerts / 1,000 normal hours"]
        streamlit.dataframe(display_comparison.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "False alerts / 1,000 normal hours": "{:.1f}"}), hide_index=True, width="stretch")
    with stations:
        streamlit.subheader("Station check")
        station_metrics = station_metrics.rename(columns={"station": "STATION"})
        merged = station_metrics.merge(clean_alerts, on="STATION", how="left")
        station = streamlit.selectbox("Choose a station", sorted(merged["STATION"].unique()))
        metric = merged[merged["STATION"] == station].iloc[0]
        first, second, third = streamlit.columns(3)
        first.metric("F1 on injected faults", f"{metric['f1']:.3f}")
        second.metric("Recall", f"{metric['recall']:.3f}")
        third.metric("Clean-data alerts / 1,000 hours", f"{metric['likely_fault_alerts_per_1000_valid_hours']:.1f}")
        if(station == "ANAND_VIHAR_DPCC"):
            streamlit.warning("Anand Vihar has the highest clean-data alert rate in this five-station test. Treat these as leads for investigation, not confirmed sensor failures.")
        if(holdout is None):
            streamlit.info("This copy shows the saved evaluation summaries. Run the local CPCB evaluation to explore the hourly readings.")
        else:
            selected = holdout[["TIMESTAMP", station]].dropna().set_index("TIMESTAMP")
            if(selected.empty):
                streamlit.info("No valid hourly readings are available for this station.")
            else:
                minimum = selected.index.min().date()
                maximum = selected.index.max().date()
                start = max(minimum, maximum - pandas.Timedelta(days=13))
                dates = streamlit.date_input("Date range", value=(start, maximum), min_value=minimum, max_value=maximum)
                if(len(dates) == 2):
                    start, end = dates
                    window = selected.loc[pandas.Timestamp(start):pandas.Timestamp(end) + pandas.Timedelta(days=1)]
                    streamlit.line_chart(window.rename(columns={station: "PM2.5 (µg/m3)"}), color="#315d8c", height=310)
    with data:
        streamlit.subheader("Data record")
        streamlit.markdown("<div class='section-note'>Official CPCB hourly PM2.5 exports used in the final holdout test. The dashboard is read-only and does not connect to live station feeds.</div>", unsafe_allow_html=True)
        first, second = streamlit.columns(2)
        first.dataframe(quality_report, hide_index=True, width="stretch")
        if(holdout is not None):
            second.dataframe(holdout.tail(12).style.format(precision=1), hide_index=True, width="stretch")


def main():
    streamlit.set_page_config(page_title="CAAQMS Quality Control", layout="wide")
    apply_dashboard_style()
    final_dashboard()


if(__name__ == "__main__"):
    main()
