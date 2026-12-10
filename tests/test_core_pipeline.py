import numpy
import pandas
import pytest

from source.config import DATA_PATH
from source.data_loader import AirQualityDataset
from source.data_validator import DataValidator
from source.classifier import InterpretableQualityClassifier
from source.evaluator import Evaluator
from source.fault_injector import FaultInjector
from source.feature_engineering import FeatureEngineer
from source.peer_selector import PeerSelector


def small_data(hours=72):
    timestamps = pandas.date_range("2023-01-01", periods=hours, freq="h")
    values = numpy.arange(hours, dtype=float) + 50
    return pandas.DataFrame({"TIMESTAMP": timestamps, "ANAND VIHAR": values, "VIVEK VIHAR": values + 1, "PATPARGANJ": values + 2, "IHBAS": values + 3, "ITO": values + 4})


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Requires the local CPCB core dataset")
def test_loader_has_expected_three_year_timeline():
    data = AirQualityDataset().load()
    assert len(data) == 26304
    assert data["TIMESTAMP"].duplicated().sum() == 0
    assert data["TIMESTAMP"].min() == pandas.Timestamp("2023-01-01 00:00:00")


def test_validator_counts_missing_values_without_filling_them():
    data = small_data()
    data.loc[0, "ITO"] = numpy.nan
    assert DataValidator(data).missing_values_by_station()["ITO"] == 1


def test_peer_ranking_uses_training_only():
    training = small_data(30)
    later = small_data(30)
    later["TIMESTAMP"] = pandas.date_range("2024-01-01", periods=30, freq="h")
    later["VIVEK VIHAR"] = numpy.arange(30)[::-1]
    first = PeerSelector(pandas.concat([training, later], ignore_index=True))
    second = PeerSelector(training)
    pandas.testing.assert_series_equal(first.get_ranked_peers("ANAND VIHAR"), second.get_ranked_peers("ANAND VIHAR"))


def test_temporal_feature_does_not_use_future_value():
    data = small_data()
    before = FeatureEngineer(data, PeerSelector(data)).calculate_temporal_anomaly("ANAND VIHAR")
    changed = data.copy()
    changed.loc[50, "ANAND VIHAR"] = 10000
    after = FeatureEngineer(changed, PeerSelector(changed)).calculate_temporal_anomaly("ANAND VIHAR")
    assert before.iloc[49] == after.iloc[49]


def test_rolling_mad_is_median_absolute_deviation():
    data = small_data()
    data.loc[:23, "ANAND VIHAR"] = [1] * 23 + [100]
    assert FeatureEngineer(data, PeerSelector(data)).calculate_rolling_mad("ANAND VIHAR").iloc[24] == 0


def test_insufficient_peers_stays_missing():
    data = small_data()
    data.loc[10, ["VIVEK VIHAR", "PATPARGANJ", "IHBAS", "ITO"]] = numpy.nan
    features = FeatureEngineer(data, PeerSelector(data)).calculate_features_for_station("ANAND VIHAR")
    assert pandas.isna(features.loc[10, "PEER_DISAGREEMENT"])


def test_drift_slope_is_positive_for_rising_disagreement():
    data = small_data()
    data.loc[40:45, "ANAND VIHAR"] += numpy.arange(6) * 20
    features = FeatureEngineer(data, PeerSelector(data)).calculate_features_for_station("ANAND VIHAR")
    assert features.loc[45, "DRIFT_TREND"] > 0


def test_event_coherence_is_high_for_controlled_network_change():
    data = small_data()
    data.loc[40:, ["ANAND VIHAR", "VIVEK VIHAR", "PATPARGANJ", "IHBAS", "ITO"]] += 100
    coherence = FeatureEngineer(data, PeerSelector(data)).calculate_event_coherence("ANAND VIHAR")
    assert coherence.iloc[40] == 1.0


def test_event_coherence_is_low_for_an_isolated_target_change():
    data = small_data()
    data[["VIVEK VIHAR", "PATPARGANJ", "IHBAS", "ITO"]] = 50.0
    data.loc[40, "ANAND VIHAR"] += 100
    coherence = FeatureEngineer(data, PeerSelector(data)).calculate_event_coherence("ANAND VIHAR")
    assert coherence.iloc[40] == 0.0


def test_persistence_is_zero_for_a_flatline():
    data = small_data()
    data.loc[30:35, "ANAND VIHAR"] = 100.0
    persistence = FeatureEngineer(data, PeerSelector(data)).calculate_persistence("ANAND VIHAR")
    assert persistence.iloc[35] == 0.0


def test_fault_injection_is_reproducible_and_non_overlapping():
    data = small_data(400)
    _, ledger_one, truth_one = FaultInjector(data).inject_random_faults(number_per_type=2, seed=7)
    _, ledger_two, _ = FaultInjector(data).inject_random_faults(number_per_type=2, seed=7)
    pandas.testing.assert_frame_equal(ledger_one, ledger_two)
    assert not truth_one.duplicated(["TIMESTAMP", "STATION"]).any()
    assert len(ledger_one) == 10


@pytest.mark.parametrize("fault_type", ["SPIKE", "BIAS", "DRIFT", "GAIN", "STUCK"])
def test_each_fault_type_is_recorded(fault_type):
    _, ledger, _ = FaultInjector(small_data(400)).inject_random_faults(number_per_type=1, seed=9)
    assert fault_type in set(ledger["fault_type"])


def test_classifier_returns_uncertain_without_target_or_peers():
    features = pandas.DataFrame({"TIMESTAMP": [pandas.Timestamp("2023-01-02")], "STATION": ["ANAND VIHAR"], "PM25": [numpy.nan], "TEMPORAL_ANOMALY": [1.0], "PEER_DISAGREEMENT": [numpy.nan], "EVENT_COHERENCE": [numpy.nan], "PERSISTENCE": [1.0], "DRIFT_TREND": [1.0]})
    training = FeatureEngineer(small_data(), PeerSelector(small_data())).calculate_features_for_all_stations()
    result = InterpretableQualityClassifier().fit(training).predict(features)
    assert result.loc[0, "CLASSIFICATION"] == "UNCERTAIN"


def test_evaluator_perfect_fault_predictions_have_perfect_recall():
    predictions = pandas.DataFrame({"TIMESTAMP": [pandas.Timestamp("2023-01-01")], "STATION": ["ITO"], "CLASSIFICATION": ["LIKELY_SENSOR_FAULT"]})
    truth = pandas.DataFrame({"TIMESTAMP": [pandas.Timestamp("2023-01-01")], "STATION": ["ITO"], "TRUE_FAULT": [1], "FAULT_TYPE": ["SPIKE"]})
    assert Evaluator().synthetic_metrics(predictions, truth)["recall"] == 1.0
