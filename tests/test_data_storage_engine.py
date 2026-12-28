
import sqlite3

import pandas as pd
import pytest

from python.data_storage.data_storage_engine import (
    DataStorageEngine,
    DataStorageError,
)


@pytest.fixture
def engine(tmp_path):
    database_path = tmp_path / "test_football.db"
    return DataStorageEngine(str(database_path))


@pytest.fixture
def historical_data():
    return pd.DataFrame([
        {
            "date": "2026-12-01",
            "league": "Premier League",
            "season": "2026/2027",
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "home_goals": 2,
            "away_goals": 1,
            "full_time_result": "H",
        },
        {
            "date": "2026-12-02",
            "league": "Premier League",
            "season": "2026/2027",
            "home_team": "Liverpool",
            "away_team": "Manchester City",
            "home_goals": 1,
            "away_goals": 1,
            "full_time_result": "D",
        },
    ])


@pytest.fixture
def fixture_data():
    return pd.DataFrame([
        {
            "fixture_id": "FIX001",
            "date": "2026-12-25",
            "kickoff_time": "15:00",
            "league": "Premier League",
            "home_team": "Arsenal",
            "away_team": "Manchester United",
            "status": "scheduled",
        },
        {
            "fixture_id": "FIX002",
            "date": "2026-12-26",
            "kickoff_time": "17:30",
            "league": "Premier League",
            "home_team": "Liverpool",
            "away_team": "Chelsea",
            "status": "scheduled",
        },
    ])


@pytest.fixture
def odds_data():
    return pd.DataFrame([
        {
            "fixture_date": "2026-12-25",
            "home_team": "Arsenal",
            "away_team": "Manchester United",
            "league": "Premier League",
            "market": "1X2",
            "selection": "Home",
            "odds": 1.85,
            "bookmaker": "Bookmaker A",
            "source": "test",
            "collected_at": "2026-12-21T10:00:00+03:00",
        },
        {
            "fixture_date": "2026-12-25",
            "home_team": "Arsenal",
            "away_team": "Manchester United",
            "league": "Premier League",
            "market": "1X2",
            "selection": "Away",
            "odds": 4.20,
            "bookmaker": "Bookmaker A",
            "source": "test",
            "collected_at": "2026-12-21T10:00:00+03:00",
        },
    ])


def test_engine_imports(engine):
    assert isinstance(engine, DataStorageEngine)


def test_database_is_created(engine):
    engine.initialize_database()
    assert engine.database_path.exists()


def test_database_tables_are_created(engine):
    engine.initialize_database()

    with sqlite3.connect(engine.database_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

    assert "historical_matches" in tables
    assert "fixtures" in tables
    assert "odds" in tables


def test_initialize_database_is_idempotent(engine):
    engine.initialize_database()
    engine.initialize_database()

    assert engine.database_path.exists()


def test_store_historical_matches(engine, historical_data):
    result = engine.store_historical_matches(historical_data)

    assert result["inserted"] == 2
    assert result["duplicates"] == 0


def test_retrieve_historical_matches(engine, historical_data):
    engine.store_historical_matches(historical_data)

    result = engine.get_historical_matches()

    assert len(result) == 2
    assert "Arsenal" in result["home_team"].values


def test_historical_duplicate_is_prevented(engine, historical_data):
    engine.store_historical_matches(historical_data)
    result = engine.store_historical_matches(historical_data)

    assert result["inserted"] == 0
    assert result["duplicates"] == 2


def test_store_fixtures(engine, fixture_data):
    result = engine.store_fixtures(fixture_data)

    assert result["inserted"] == 2
    assert result["duplicates"] == 0


def test_retrieve_fixtures(engine, fixture_data):
    engine.store_fixtures(fixture_data)

    result = engine.get_fixtures()

    assert len(result) == 2
    assert "Arsenal" in result["home_team"].values


def test_fixture_duplicate_is_prevented(engine, fixture_data):
    engine.store_fixtures(fixture_data)
    result = engine.store_fixtures(fixture_data)

    assert result["inserted"] == 0
    assert result["duplicates"] == 2


def test_store_odds(engine, odds_data):
    result = engine.store_odds(odds_data)

    assert result["inserted"] == 2
    assert result["duplicates"] == 0


def test_retrieve_odds(engine, odds_data):
    engine.store_odds(odds_data)

    result = engine.get_odds()

    assert len(result) == 2
    assert "Home" in result["selection"].values


def test_odds_duplicate_is_prevented(engine, odds_data):
    engine.store_odds(odds_data)
    result = engine.store_odds(odds_data)

    assert result["inserted"] == 0
    assert result["duplicates"] == 2


def test_different_bookmakers_are_stored(engine, odds_data):
    engine.store_odds(odds_data)

    second = odds_data.iloc[[0]].copy()
    second["bookmaker"] = "Bookmaker B"

    result = engine.store_odds(second)

    assert result["inserted"] == 1
    assert len(engine.get_odds()) == 3



def test_filter_historical_matches_includes_away_team(
    engine,
    historical_data,
):
    engine.store_historical_matches(historical_data)

    result = engine.get_historical_matches(team="Chelsea")

    assert len(result) == 1
    assert result.iloc[0]["home_team"] == "Arsenal"
    assert result.iloc[0]["away_team"] == "Chelsea"


def test_filter_historical_matches_by_team_and_league(
    engine,
    historical_data,
):
    engine.store_historical_matches(historical_data)

    result = engine.get_historical_matches(
        team="Chelsea",
        league="Premier League",
    )

    assert len(result) == 1
    assert result.iloc[0]["home_team"] == "Arsenal"


def test_filter_historical_matches_returns_empty_for_unknown_team(
    engine,
    historical_data,
):
    engine.store_historical_matches(historical_data)

    result = engine.get_historical_matches(team="Unknown FC")

    assert result.empty


def test_filter_historical_matches_by_league(engine, historical_data):
    engine.store_historical_matches(historical_data)

    result = engine.get_historical_matches(league="Premier League")

    assert len(result) == 2


def test_filter_fixtures_by_date(engine, fixture_data):
    engine.store_fixtures(fixture_data)

    result = engine.get_fixtures(date="2026-12-25")

    assert len(result) == 1


def test_filter_odds_by_market(engine, odds_data):
    engine.store_odds(odds_data)

    result = engine.get_odds(market="1X2")

    assert len(result) == 2


def test_empty_historical_data_is_supported(engine):
    data = pd.DataFrame(columns=[
        "date", "home_team", "away_team", "home_goals", "away_goals"
    ])

    result = engine.store_historical_matches(data)

    assert result["inserted"] == 0


def test_empty_fixture_data_is_supported(engine):
    data = pd.DataFrame(columns=[
        "date", "home_team", "away_team"
    ])

    result = engine.store_fixtures(data)

    assert result["inserted"] == 0


def test_empty_odds_data_is_supported(engine):
    data = pd.DataFrame(columns=[
        "fixture_date", "home_team", "away_team",
        "market", "selection", "odds", "collected_at"
    ])

    result = engine.store_odds(data)

    assert result["inserted"] == 0


def test_missing_historical_columns_raise_error(engine):
    with pytest.raises(DataStorageError):
        engine.store_historical_matches(
            pd.DataFrame([{"home_team": "Arsenal"}])
        )


def test_missing_fixture_columns_raise_error(engine):
    with pytest.raises(DataStorageError):
        engine.store_fixtures(
            pd.DataFrame([{"home_team": "Arsenal"}])
        )


def test_missing_odds_columns_raise_error(engine):
    with pytest.raises(DataStorageError):
        engine.store_odds(
            pd.DataFrame([{"home_team": "Arsenal"}])
        )


def test_non_dataframe_input_raises_error(engine):
    with pytest.raises(DataStorageError):
        engine.store_historical_matches([])



def test_invalid_database_path_raises_error(tmp_path):
    existing_file = tmp_path / "not_a_folder"
    existing_file.write_text("This is a file.")

    invalid_path = existing_file / "football.db"

    with pytest.raises(DataStorageError):
        DataStorageEngine(str(invalid_path))



def test_clear_database_records(engine, historical_data):
    engine.store_historical_matches(historical_data)

    result = engine.clear_historical_matches()

    assert result == 2
    assert engine.get_historical_matches().empty


def test_database_record_counts(engine, historical_data, fixture_data, odds_data):
    engine.store_historical_matches(historical_data)
    engine.store_fixtures(fixture_data)
    engine.store_odds(odds_data)

    counts = engine.get_record_counts()

    assert counts["historical_matches"] == 2
    assert counts["fixtures"] == 2
    assert counts["odds"] == 2


def test_close_connection_method_exists(engine):
    assert callable(engine.close)
