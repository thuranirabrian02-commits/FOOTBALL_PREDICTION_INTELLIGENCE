
from pathlib import Path

import pandas as pd
import pytest

from python.data_collection.fixture_collector import (
    FixtureCollector,
    FixtureCollectionError,
    FixtureCollectionResult,
)


def write_csv(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "fixtures.csv"
    path.write_text(content, encoding="utf-8")
    return path


def test_imports_fixture_collector_classes():
    assert FixtureCollector is not None
    assert FixtureCollectionError is not None
    assert FixtureCollectionResult is not None


def test_loads_valid_fixtures(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam,AwayTeam,Div,Time\n"
        "21/12/2026,Arsenal,Chelsea,E0,15:00\n"
        "22/12/2026,Liverpool,Everton,E0,17:30\n",
    )

    result = FixtureCollector().load_csv(path)

    assert result.success
    assert result.total_rows == 2
    assert result.accepted_rows == 2
    assert result.rejected_rows == 0
    assert len(result.fixtures) == 2
    assert result.fixtures.iloc[0]["home_team"] == "Arsenal"
    assert result.fixtures.iloc[0]["away_team"] == "Chelsea"
    assert result.fixtures.iloc[0]["league"] == "E0"
    assert result.fixtures.iloc[0]["kickoff_time"] == "15:00"


def test_standardizes_fixture_columns(tmp_path):
    path = write_csv(
        tmp_path,
        "match_date,home,away,competition,kickoff\n"
        "2026-12-21,Arsenal,Chelsea,Premier League,15:00\n",
    )

    result = FixtureCollector().load_csv(path)

    assert result.accepted_rows == 1
    assert "date" in result.fixtures.columns
    assert "home_team" in result.fixtures.columns
    assert "away_team" in result.fixtures.columns
    assert "league" in result.fixtures.columns
    assert "kickoff_time" in result.fixtures.columns


def test_rejects_missing_home_team(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam,AwayTeam\n"
        "21/12/2026,,Chelsea\n",
    )

    result = FixtureCollector().load_csv(path)

    assert result.accepted_rows == 0
    assert result.rejected_rows == 1
    assert "missing_home_team" in result.rejected.iloc[0]["rejection_reason"]


def test_rejects_missing_away_team(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam,AwayTeam\n"
        "21/12/2026,Arsenal,\n",
    )

    result = FixtureCollector().load_csv(path)

    assert result.accepted_rows == 0
    assert result.rejected_rows == 1
    assert "missing_away_team" in result.rejected.iloc[0]["rejection_reason"]


def test_rejects_invalid_date(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam,AwayTeam\n"
        "invalid-date,Arsenal,Chelsea\n",
    )

    result = FixtureCollector().load_csv(path)

    assert result.accepted_rows == 0
    assert result.rejected_rows == 1
    assert "invalid_or_missing_date" in result.rejected.iloc[0]["rejection_reason"]


def test_rejects_identical_home_and_away_teams(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam,AwayTeam\n"
        "21/12/2026,Arsenal,Arsenal\n",
    )

    result = FixtureCollector().load_csv(path)

    assert result.accepted_rows == 0
    assert result.rejected_rows == 1
    assert (
        "home_and_away_team_are_identical"
        in result.rejected.iloc[0]["rejection_reason"]
    )


def test_removes_duplicate_fixtures(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam,AwayTeam,Div,Time\n"
        "21/12/2026,Arsenal,Chelsea,E0,15:00\n"
        "21/12/2026,Arsenal,Chelsea,E0,15:00\n",
    )

    result = FixtureCollector().load_csv(path)

    assert result.accepted_rows == 1
    assert result.rejected_rows == 1
    assert result.duplicate_rows == 1
    assert (
        result.rejected.iloc[0]["rejection_reason"]
        == "duplicate_fixture"
    )


def test_different_kickoff_times_are_not_duplicates(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam,AwayTeam,Div,Time\n"
        "21/12/2026,Arsenal,Chelsea,E0,15:00\n"
        "21/12/2026,Arsenal,Chelsea,E0,17:30\n",
    )

    result = FixtureCollector().load_csv(path)

    assert result.accepted_rows == 2
    assert result.duplicate_rows == 0


def test_different_leagues_are_not_duplicates(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam,AwayTeam,Div,Time\n"
        "21/12/2026,Arsenal,Chelsea,E0,15:00\n"
        "21/12/2026,Arsenal,Chelsea,E1,15:00\n",
    )

    result = FixtureCollector().load_csv(path)

    assert result.accepted_rows == 2
    assert result.duplicate_rows == 0


def test_applies_league_and_season_metadata(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam,AwayTeam\n"
        "21/12/2026,Arsenal,Chelsea\n",
    )

    result = FixtureCollector().load_csv(
        path,
        league="Premier League",
        season="2026/2027",
    )

    assert result.fixtures.iloc[0]["league"] == "Premier League"
    assert result.fixtures.iloc[0]["season"] == "2026/2027"


def test_preserves_fixture_identifier(tmp_path):
    path = write_csv(
        tmp_path,
        "FixtureID,Date,HomeTeam,AwayTeam\n"
        "FIX-001,21/12/2026,Arsenal,Chelsea\n",
    )

    result = FixtureCollector().load_csv(path)

    assert result.fixtures.iloc[0]["fixture_id"] == "FIX-001"


def test_result_summary():
    result = FixtureCollectionResult(
        fixtures=pd.DataFrame(),
        rejected=pd.DataFrame(),
        source_file="fixtures.csv",
        total_rows=5,
        accepted_rows=3,
        rejected_rows=2,
        duplicate_rows=1,
    )

    summary = result.summary()

    assert summary["source_file"] == "fixtures.csv"
    assert summary["total_rows"] == 5
    assert summary["accepted_rows"] == 3
    assert summary["rejected_rows"] == 2
    assert summary["duplicate_rows"] == 1
    assert result.success


def test_empty_result_is_not_successful():
    result = FixtureCollectionResult(
        fixtures=pd.DataFrame(),
        rejected=pd.DataFrame(),
        source_file="fixtures.csv",
        total_rows=0,
        accepted_rows=0,
        rejected_rows=0,
        duplicate_rows=0,
    )

    assert not result.success


def test_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        FixtureCollector().load_csv(tmp_path / "missing.csv")


def test_rejects_non_csv_file(tmp_path):
    path = tmp_path / "fixtures.txt"
    path.write_text("fixture data", encoding="utf-8")

    with pytest.raises(FixtureCollectionError):
        FixtureCollector().load_csv(path)


def test_rejects_csv_missing_required_columns(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam\n"
        "21/12/2026,Arsenal\n",
    )

    with pytest.raises(FixtureCollectionError):
        FixtureCollector().load_csv(path)


def test_saves_accepted_and_rejected_fixtures(tmp_path):
    path = write_csv(
        tmp_path,
        "Date,HomeTeam,AwayTeam\n"
        "21/12/2026,Arsenal,Chelsea\n"
        "invalid-date,Liverpool,Everton\n",
    )

    result = FixtureCollector().load_csv(path)

    accepted_path = tmp_path / "processed" / "fixtures.csv"
    rejected_path = tmp_path / "rejected" / "fixtures.csv"

    saved_accepted = FixtureCollector.save_processed(
        result,
        accepted_path,
    )
    saved_rejected = FixtureCollector.save_rejected(
        result,
        rejected_path,
    )

    assert saved_accepted.exists()
    assert saved_rejected.exists()

    accepted_data = pd.read_csv(saved_accepted)
    rejected_data = pd.read_csv(saved_rejected)

    assert len(accepted_data) == 1
    assert len(rejected_data) == 1
