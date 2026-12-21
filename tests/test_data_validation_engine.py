
from __future__ import annotations

import pandas as pd
import pytest

from python.data_collection import (
    DataValidationEngine,
    DataValidationError,
    DataValidationResult,
)


@pytest.fixture
def engine():
    return DataValidationEngine()


@pytest.fixture
def historical_data():
    return pd.DataFrame(
        [
            {
                "date": "2026-12-01",
                "league": "EPL",
                "season": "2026/2027",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_goals": 2,
                "away_goals": 1,
            },
            {
                "date": "2026-12-02",
                "league": "EPL",
                "season": "2026/2027",
                "home_team": "Liverpool",
                "away_team": "Everton",
                "home_goals": 3,
                "away_goals": 0,
            },
        ]
    )


@pytest.fixture
def fixture_data():
    return pd.DataFrame(
        [
            {
                "fixture_id": "FIX001",
                "date": "2026-12-22",
                "league": "EPL",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "status": "scheduled",
            },
            {
                "fixture_id": "FIX002",
                "date": "2026-12-23",
                "league": "La Liga",
                "home_team": "Barcelona",
                "away_team": "Real Madrid",
                "status": "scheduled",
            },
        ]
    )


@pytest.fixture
def odds_data():
    return pd.DataFrame(
        [
            {
                "fixture_date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "league": "EPL",
                "market": "1X2",
                "selection": "HOME",
                "odds": 1.85,
                "bookmaker": "Bookmaker A",
                "source": "manual_csv",
                "collected_at": "2026-12-21T10:00:00Z",
            },
            {
                "fixture_date": "2026-12-23",
                "home_team": "Barcelona",
                "away_team": "Real Madrid",
                "league": "La Liga",
                "market": "1X2",
                "selection": "DRAW",
                "odds": 3.20,
                "bookmaker": "Bookmaker B",
                "source": "manual_csv",
                "collected_at": "2026-12-21T10:00:00Z",
            },
        ]
    )


def test_engine_imports():
    assert DataValidationEngine is not None


def test_error_imports():
    assert issubclass(DataValidationError, Exception)


def test_result_imports():
    assert DataValidationResult is not None


def test_validate_historical_data_returns_result(
    engine, historical_data
):
    result = engine.validate(historical_data, "historical")

    assert isinstance(result, DataValidationResult)


def test_validate_fixture_data_returns_result(
    engine, fixture_data
):
    result = engine.validate(fixture_data, "fixtures")

    assert isinstance(result, DataValidationResult)


def test_validate_odds_data_returns_result(
    engine, odds_data
):
    result = engine.validate(odds_data, "odds")

    assert isinstance(result, DataValidationResult)


def test_valid_historical_records_are_accepted(
    engine, historical_data
):
    result = engine.validate(historical_data, "historical")

    assert result.valid_rows == 2
    assert result.rejected_rows == 0
    assert result.success is True


def test_valid_fixture_records_are_accepted(
    engine, fixture_data
):
    result = engine.validate(fixture_data, "fixtures")

    assert result.valid_rows == 2
    assert result.rejected_rows == 0
    assert result.success is True


def test_valid_odds_records_are_accepted(
    engine, odds_data
):
    result = engine.validate(odds_data, "odds")

    assert result.valid_rows == 2
    assert result.rejected_rows == 0
    assert result.success is True


def test_historical_negative_goals_are_rejected(
    engine, historical_data
):
    data = historical_data.copy()
    data.loc[0, "home_goals"] = -1

    result = engine.validate(data, "historical")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


def test_historical_non_numeric_goals_are_rejected(
    engine, historical_data
):
    data = historical_data.copy()
    data["home_goals"] = data["home_goals"].astype(object)
    data.loc[0, "home_goals"] = "invalid"

    result = engine.validate(data, "historical")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


def test_historical_missing_team_name_is_rejected(
    engine, historical_data
):
    data = historical_data.copy()
    data.loc[0, "home_team"] = ""

    result = engine.validate(data, "historical")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


def test_historical_invalid_date_is_rejected(
    engine, historical_data
):
    data = historical_data.copy()
    data.loc[0, "date"] = "not-a-date"

    result = engine.validate(data, "historical")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


def test_fixture_identical_teams_are_rejected(
    engine, fixture_data
):
    data = fixture_data.copy()
    data.loc[0, "away_team"] = data.loc[0, "home_team"]

    result = engine.validate(data, "fixtures")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


def test_fixture_invalid_date_is_rejected(
    engine, fixture_data
):
    data = fixture_data.copy()
    data.loc[0, "date"] = "invalid-date"

    result = engine.validate(data, "fixtures")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


def test_odds_at_or_below_one_are_rejected(
    engine, odds_data
):
    data = odds_data.copy()
    data.loc[0, "odds"] = 1.0

    result = engine.validate(data, "odds")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


def test_negative_odds_are_rejected(
    engine, odds_data
):
    data = odds_data.copy()
    data.loc[0, "odds"] = -2.5

    result = engine.validate(data, "odds")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


def test_non_numeric_odds_are_rejected(
    engine, odds_data
):
    data = odds_data.copy()
    data["odds"] = data["odds"].astype(object)
    data.loc[0, "odds"] = "invalid"

    result = engine.validate(data, "odds")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


def test_odds_missing_selection_are_rejected(
    engine, odds_data
):
    data = odds_data.copy()
    data.loc[0, "selection"] = ""

    result = engine.validate(data, "odds")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


def test_odds_invalid_collection_timestamp_is_rejected(
    engine, odds_data
):
    data = odds_data.copy()
    data.loc[0, "collected_at"] = "invalid-timestamp"

    result = engine.validate(data, "odds")

    assert result.valid_rows == 1
    assert result.rejected_rows == 1


@pytest.mark.parametrize(
    "dataset_type",
    ["historical", "fixtures", "odds"],
)
def test_missing_required_columns_raise_error(
    engine, dataset_type
):
    data = pd.DataFrame({"unrelated_column": [1, 2]})

    with pytest.raises(DataValidationError):
        engine.validate(data, dataset_type)


def test_unsupported_dataset_type_raises_error(
    engine, historical_data
):
    with pytest.raises(DataValidationError):
        engine.validate(historical_data, "unsupported")


def test_duplicate_historical_records_are_removed(
    engine, historical_data
):
    data = pd.concat(
        [historical_data, historical_data.iloc[[0]]],
        ignore_index=True,
    )

    result = engine.validate(data, "historical")

    assert result.total_rows == 3
    assert result.valid_rows == 2
    assert result.duplicate_rows == 1
    assert result.rejected_rows == 1


def test_duplicate_fixture_records_are_removed(
    engine, fixture_data
):
    data = pd.concat(
        [fixture_data, fixture_data.iloc[[0]]],
        ignore_index=True,
    )

    result = engine.validate(data, "fixtures")

    assert result.total_rows == 3
    assert result.valid_rows == 2
    assert result.duplicate_rows == 1
    assert result.rejected_rows == 1


def test_duplicate_odds_records_are_removed(
    engine, odds_data
):
    data = pd.concat(
        [odds_data, odds_data.iloc[[0]]],
        ignore_index=True,
    )

    result = engine.validate(data, "odds")

    assert result.total_rows == 3
    assert result.valid_rows == 2
    assert result.duplicate_rows == 1
    assert result.rejected_rows == 1


def test_different_bookmakers_are_not_duplicates(
    engine, odds_data
):
    additional = odds_data.iloc[[0]].copy()
    additional.loc[:, "bookmaker"] = "Bookmaker C"

    data = pd.concat(
        [odds_data.iloc[[0]], additional],
        ignore_index=True,
    )

    result = engine.validate(data, "odds")

    assert result.valid_rows == 2
    assert result.duplicate_rows == 0


def test_summary_contains_validation_statistics(
    engine, historical_data
):
    result = engine.validate(historical_data, "historical")

    summary = result.summary()

    assert summary["dataset_type"] == "historical"
    assert summary["total_rows"] == 2
    assert summary["valid_rows"] == 2
    assert summary["rejected_rows"] == 0
    assert summary["duplicate_rows"] == 0


def test_validated_and_rejected_data_are_dataframes(
    engine, historical_data
):
    result = engine.validate(historical_data, "historical")

    assert isinstance(result.validated, pd.DataFrame)
    assert isinstance(result.rejected, pd.DataFrame)


def test_rejected_records_include_rejection_reason(
    engine, historical_data
):
    data = historical_data.copy()
    data.loc[0, "home_goals"] = -1

    result = engine.validate(data, "historical")

    assert result.rejected_rows == 1
    assert "rejection_reason" in result.rejected.columns


def test_empty_dataframe_with_required_columns_is_supported(
    engine,
):
    data = pd.DataFrame(
        columns=[
            "date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
        ]
    )

    result = engine.validate(data, "historical")

    assert result.total_rows == 0
    assert result.valid_rows == 0
    assert result.rejected_rows == 0
    assert result.success is False
