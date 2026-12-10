import pytest

from source.final_holdout_evaluation import HOLDOUT_STATIONS, HOLDOUT_YEAR, build_holdout_context, read_wide_data
from source.final_holdout_evaluation import CORE_PATH, HOLDOUT_PATH


@pytest.mark.skipif(not CORE_PATH.exists() or not HOLDOUT_PATH.exists(), reason="Requires the local CPCB core and 2026 holdout data")
def test_holdout_context_has_five_stations_and_a_continuous_timeline():
    context = build_holdout_context(read_wide_data(CORE_PATH), read_wide_data(HOLDOUT_PATH))
    assert list(context.columns) == ["TIMESTAMP", *HOLDOUT_STATIONS]
    assert context["TIMESTAMP"].duplicated().sum() == 0
    assert context["TIMESTAMP"].dt.year.max() == HOLDOUT_YEAR
