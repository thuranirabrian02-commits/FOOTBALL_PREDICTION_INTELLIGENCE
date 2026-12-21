import pandas as pd
import pytest

from python.data_collection.historical_data_collector import (
    HistoricalDataCollector,
    HistoricalDataError,
)

@pytest.fixture
def collector():
    return HistoricalDataCollector()

@pytest.fixture
def sample_csv(tmp_path):
    data = pd.DataFrame(
        [
            {
                "Div": "E0",
                "Date": "01/08/2025",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 1,
                "FTR": "H",
                "HTHG": 1,
                "HTAG": 0,
                "HTR": "H",
                "HS": 15,
                "AS": 8,
                "B365H": 1.80,
                "B365D": 3.60,
                "B365A": 4.50,
                "B365>2.5": 1.90,
                "B365<2.5": 1.95,
            },
            {
                "Div": "E0",
                "Date": "02/08/2025",
                "HomeTeam": "Liverpool",
                "AwayTeam": "Everton",
                "FTHG": 1,
                "FTAG": 1,
                "FTR": "D",
                "HTHG": 0,
                "HTAG": 1,
                "HTR": "A",
                "HS": 12,
                "AS": 10,
                "B365H": 2.00,
                "B365D": 3.20,
                "B365A": 3.80,
            },
        ]
    )

    path = tmp_path / "historical_matches.csv"
    data.to_csv(path, index=False)

    return path

def test_loads_valid_football_data_csv(collector, sample_csv):
    result = collector.load_csv(sample_csv)

    assert result.total_rows == 2
    assert result.accepted_rows == 2
    assert result.rejected_rows == 0
    assert len(result.matches) == 2

def test_standardizes_football_data_column_names(
    collector,
    sample_csv,
):
    result = collector.load_csv(sample_csv)

    assert "home_team" in result.matches.columns
    assert "away_team" in result.matches.columns
    assert "home_goals" in result.matches.columns
    assert "away_goals" in result.matches.columns
    assert "full_time_result" in result.matches.columns

def test_parses_day_first_dates(collector, sample_csv):
    result = collector.load_csv(sample_csv)

    assert result.matches.iloc[0]["date"] == pd.Timestamp("2025-08-01")
    assert result.matches.iloc[1]["date"] == pd.Timestamp("2025-08-02")

def test_derives_full_time_result_from_scores(
    collector,
    sample_csv,
):
    result = collector.load_csv(sample_csv)

    assert result.matches.iloc[0]["full_time_result"] == "H"
    assert result.matches.iloc[1]["full_time_result"] == "D"

def test_derives_half_time_result_from_scores(
    collector,
    sample_csv,
):
    result = collector.load_csv(sample_csv)

    assert result.matches.iloc[0]["half_time_result"] == "H"
    assert result.matches.iloc[1]["half_time_result"] == "A"

def test_preserves_odds_and_match_statistics(
    collector,
    sample_csv,
):
    result = collector.load_csv(sample_csv)

    first_match = result.matches.iloc[0]

    assert first_match["odds_home"] == pytest.approx(1.80)
    assert first_match["odds_draw"] == pytest.approx(3.60)
    assert first_match["odds_away"] == pytest.approx(4.50)
    assert first_match["odds_over_25"] == pytest.approx(1.90)
    assert first_match["odds_under_25"] == pytest.approx(1.95)
    assert first_match["home_shots"] == 15
    assert first_match["away_shots"] == 8

def test_applies_league_and_season_metadata(
    collector,
    sample_csv,
):
    result = collector.load_csv(
        sample_csv,
        league="Premier League",
        season="2025/2026",
    )

    assert set(result.matches["league"]) == {"Premier League"}
    assert set(result.matches["season"]) == {"2025/2026"}

def test_rejects_invalid_match_records(collector, tmp_path):
    data = pd.DataFrame(
        [
            {
                "Date": "not-a-date",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 1,
            },
            {
                "Date": "03/08/2025",
                "HomeTeam": "",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 1,
            },
            {
                "Date": "04/08/2025",
                "HomeTeam": "Liverpool",
                "AwayTeam": "Everton",
                "FTHG": -1,
                "FTAG": 0,
            },
        ]
    )

    path = tmp_path / "invalid_matches.csv"
    data.to_csv(path, index=False)

    result = collector.load_csv(path)

    assert result.accepted_rows == 0
    assert result.rejected_rows == 3

    reasons = ";".join(result.rejected["rejection_reason"].tolist())

    assert "invalid_or_missing_date" in reasons
    assert "missing_home_team" in reasons
    assert "invalid_home_goals" in reasons

def test_rejects_duplicate_fixtures(collector, tmp_path):
    data = pd.DataFrame(
        [
            {
                "Div": "E0",
                "Date": "01/08/2025",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 1,
            },
            {
                "Div": "E0",
                "Date": "01/08/2025",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 1,
            },
        ]
    )

    path = tmp_path / "duplicate_matches.csv"
    data.to_csv(path, index=False)

    result = collector.load_csv(path)

    assert result.accepted_rows == 1
    assert result.duplicate_rows == 1
    assert result.rejected_rows == 1

    assert (
        result.rejected.iloc[0]["rejection_reason"]
        == "duplicate_fixture"
    )

def test_rejects_result_that_disagrees_with_score(
    collector,
    tmp_path,
):
    data = pd.DataFrame(
        [
            {
                "Date": "01/08/2025",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 1,
                "FTR": "A",
            }
        ]
    )

    path = tmp_path / "wrong_result.csv"
    data.to_csv(path, index=False)

    result = collector.load_csv(path)

    assert result.accepted_rows == 0
    assert result.rejected_rows == 1
    assert (
        result.rejected.iloc[0]["rejection_reason"]
        == "full_time_result_does_not_match_score"
    )

def test_rejects_missing_required_columns(collector, tmp_path):
    data = pd.DataFrame(
        [
            {
                "Date": "01/08/2025",
                "HomeTeam": "Arsenal",
                "FTHG": 2,
            }
        ]
    )

    path = tmp_path / "missing_columns.csv"
    data.to_csv(path, index=False)

    with pytest.raises(
        HistoricalDataError,
        match="missing required columns",
    ):
        collector.load_csv(path)

def test_rejects_nonexistent_file(collector, tmp_path):
    path = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError):
        collector.load_csv(path)

def test_rejects_non_csv_file(collector, tmp_path):
    path = tmp_path / "matches.txt"
    path.write_text("football data", encoding="utf-8")

    with pytest.raises(
        HistoricalDataError,
        match="Only CSV files are supported",
    ):
        collector.load_csv(path)

def test_rejects_empty_csv(collector, tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")

    with pytest.raises(
        HistoricalDataError,
        match="empty",
    ):
        collector.load_csv(path)

def test_saves_processed_matches(collector, sample_csv, tmp_path):
    result = collector.load_csv(sample_csv)

    output_path = tmp_path / "processed" / "matches.csv"

    saved_path = collector.save_processed(result, output_path)

    assert saved_path.exists()

    saved_data = pd.read_csv(saved_path)

    assert len(saved_data) == 2
    assert "home_team" in saved_data.columns

def test_saves_rejected_matches(collector, tmp_path):
    data = pd.DataFrame(
        [
            {
                "Date": "invalid",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 1,
            }
        ]
    )

    source = tmp_path / "invalid.csv"
    data.to_csv(source, index=False)

    result = collector.load_csv(source)

    output_path = tmp_path / "rejected" / "rejected.csv"

    saved_path = collector.save_rejected(result, output_path)

    assert saved_path.exists()

    saved_data = pd.read_csv(saved_path)

    assert len(saved_data) == 1
    assert "rejection_reason" in saved_data.columns

def test_returns_correct_import_summary(collector, sample_csv):
    result = collector.load_csv(sample_csv)

    summary = result.summary()

    assert summary["total_rows"] == 2
    assert summary["accepted_rows"] == 2
    assert summary["rejected_rows"] == 0
    assert summary["duplicate_rows"] == 0