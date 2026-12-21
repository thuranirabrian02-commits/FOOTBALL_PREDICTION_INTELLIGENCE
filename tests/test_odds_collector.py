from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from python.data_collection.odds_collector import (
    OddsCollector,
    OddsCollectionError,
    OddsCollectionResult,
)


@pytest.fixture
def valid_odds_csv(tmp_path):
    data = pd.DataFrame(
        [
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "league": "Premier League",
                "market": "1X2",
                "selection": "Home",
                "odds": 2.10,
                "bookmaker": "ExampleBook",
            },
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "league": "Premier League",
                "market": "1X2",
                "selection": "Draw",
                "odds": 3.40,
                "bookmaker": "ExampleBook",
            },
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "league": "Premier League",
                "market": "1X2",
                "selection": "Away",
                "odds": 3.60,
                "bookmaker": "ExampleBook",
            },
        ]
    )

    path = tmp_path / "odds.csv"
    data.to_csv(path, index=False)
    return path


@pytest.fixture
def collection_time():
    return datetime(2026, 12, 21, 8, 30, tzinfo=timezone.utc)


def test_odds_collector_imports_successfully():
    assert OddsCollector is not None
    assert OddsCollectionError is not None
    assert OddsCollectionResult is not None


def test_collects_valid_odds_records(valid_odds_csv, collection_time):
    collector = OddsCollector()

    result = collector.collect(
        valid_odds_csv,
        source_name="ExampleBook",
        collected_at=collection_time,
    )

    assert isinstance(result, OddsCollectionResult)
    assert len(result.odds) == 3
    assert result.accepted_rows == 3
    assert result.rejected_rows == 0
    assert result.total_rows == 3


def test_result_reports_success_for_valid_data(valid_odds_csv, collection_time):
    result = OddsCollector().collect(
        valid_odds_csv,
        source_name="ExampleBook",
        collected_at=collection_time,
    )

    assert result.success is True


def test_result_summary_contains_row_counts(valid_odds_csv, collection_time):
    result = OddsCollector().collect(
        valid_odds_csv,
        source_name="ExampleBook",
        collected_at=collection_time,
    )

    summary = result.summary()

    assert "3" in str(summary)
    assert "accepted" in str(summary).lower()


def test_preserves_fixture_information(valid_odds_csv, collection_time):
    result = OddsCollector().collect(
        valid_odds_csv,
        source_name="ExampleBook",
        collected_at=collection_time,
    )

    row = result.odds.iloc[0]

    assert row["home_team"] == "Arsenal"
    assert row["away_team"] == "Chelsea"
    assert row["league"] == "Premier League"
    assert str(row["fixture_date"])[:10] == "2026-12-22"


def test_preserves_market_selection_and_price(valid_odds_csv, collection_time):
    result = OddsCollector().collect(
        valid_odds_csv,
        source_name="ExampleBook",
        collected_at=collection_time,
    )

    row = result.odds.iloc[0]

    assert row["market"] == "1x2"
    assert row["selection"].lower() == "home"
    assert row["odds"] == pytest.approx(2.10)


def test_preserves_source_name(valid_odds_csv, collection_time):
    result = OddsCollector().collect(
        valid_odds_csv,
        source_name="ExampleBook",
        collected_at=collection_time,
    )

    assert set(result.odds["source"]) == {"ExampleBook"}


def test_preserves_collection_timestamp(valid_odds_csv, collection_time):
    result = OddsCollector().collect(
        valid_odds_csv,
        source_name="ExampleBook",
        collected_at=collection_time,
    )

    timestamps = pd.to_datetime(result.odds["collected_at"], utc=True)

    assert (timestamps == pd.Timestamp(collection_time)).all()


def test_uses_source_file_name_when_source_name_is_not_supplied(
    valid_odds_csv,
    collection_time,
):
    result = OddsCollector().collect(
        valid_odds_csv,
        collected_at=collection_time,
    )

    assert result.odds["source"].iloc[0] == "odds"


def test_accepts_common_column_aliases(tmp_path, collection_time):
    data = pd.DataFrame(
        [
            {
                "match_date": "2026-12-22",
                "hometeam": "Arsenal",
                "awayteam": "Chelsea",
                "competition": "Premier League",
                "bet_type": "BTTS",
                "outcome": "Yes",
                "decimal_odds": 1.85,
                "provider": "ExampleBook",
            }
        ]
    )

    path = tmp_path / "aliases.csv"
    data.to_csv(path, index=False)

    result = OddsCollector().collect(
        path,
        collected_at=collection_time,
    )

    assert len(result.odds) == 1
    assert result.odds.iloc[0]["home_team"] == "Arsenal"
    assert result.odds.iloc[0]["away_team"] == "Chelsea"
    assert result.odds.iloc[0]["market"] == "btts"
    assert result.odds.iloc[0]["selection"] == "Yes"
    assert result.odds.iloc[0]["odds"] == pytest.approx(1.85)


@pytest.mark.parametrize(
    "market, expected",
    [
        ("1X2", "1x2"),
        ("Match Odds", "1x2"),
        ("BTTS", "btts"),
        ("Both Teams To Score", "btts"),
        ("Over/Under", "over_under"),
        ("Totals", "over_under"),
        ("Double Chance", "double_chance"),
        ("Draw No Bet", "draw_no_bet"),
        ("Asian Handicap", "asian_handicap"),
        ("European Handicap", "european_handicap"),
        ("First Half 1X2", "first_half_1x2"),
        ("Correct Score", "correct_score"),
    ],
)
def test_normalizes_supported_market_names(
    tmp_path,
    collection_time,
    market,
    expected,
):
    data = pd.DataFrame(
        [
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "market": market,
                "selection": "Home",
                "odds": 2.0,
            }
        ]
    )

    path = tmp_path / "market.csv"
    data.to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 1
    assert result.odds.iloc[0]["market"] == expected


@pytest.mark.parametrize("bad_odds", [0, 1, -1, -2.5, "invalid", None])
def test_rejects_invalid_decimal_odds(
    tmp_path,
    collection_time,
    bad_odds,
):
    data = pd.DataFrame(
        [
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "market": "1X2",
                "selection": "Home",
                "odds": bad_odds,
            }
        ]
    )

    path = tmp_path / "invalid_odds.csv"
    data.to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 0
    assert result.rejected_rows == 1


@pytest.mark.parametrize(
    "bad_value",
    ["", None, "not-a-date"],
)
def test_rejects_invalid_fixture_dates(tmp_path, collection_time, bad_value):
    data = pd.DataFrame(
        [
            {
                "date": bad_value,
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "market": "1X2",
                "selection": "Home",
                "odds": 2.0,
            }
        ]
    )

    path = tmp_path / "invalid_date.csv"
    data.to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 0
    assert result.rejected_rows == 1


def test_rejects_missing_team_names(tmp_path, collection_time):
    data = pd.DataFrame(
        [
            {
                "date": "2026-12-22",
                "home_team": "",
                "away_team": "Chelsea",
                "market": "1X2",
                "selection": "Home",
                "odds": 2.0,
            }
        ]
    )

    path = tmp_path / "missing_team.csv"
    data.to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 0
    assert result.rejected_rows == 1


def test_rejects_identical_home_and_away_teams(tmp_path, collection_time):
    data = pd.DataFrame(
        [
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Arsenal",
                "market": "1X2",
                "selection": "Home",
                "odds": 2.0,
            }
        ]
    )

    path = tmp_path / "same_team.csv"
    data.to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 0
    assert result.rejected_rows == 1


def test_rejects_missing_market(tmp_path, collection_time):
    data = pd.DataFrame(
        [
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "market": "",
                "selection": "Home",
                "odds": 2.0,
            }
        ]
    )

    path = tmp_path / "missing_market.csv"
    data.to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 0
    assert result.rejected_rows == 1


def test_rejects_unsupported_market(tmp_path, collection_time):
    data = pd.DataFrame(
        [
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "market": "Unknown Market",
                "selection": "Home",
                "odds": 2.0,
            }
        ]
    )

    path = tmp_path / "unsupported_market.csv"
    data.to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 0
    assert result.rejected_rows == 1


def test_rejects_missing_selection(tmp_path, collection_time):
    data = pd.DataFrame(
        [
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "market": "1X2",
                "selection": "",
                "odds": 2.0,
            }
        ]
    )

    path = tmp_path / "missing_selection.csv"
    data.to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 0
    assert result.rejected_rows == 1


def test_detects_duplicate_odds_records(tmp_path, collection_time):
    row = {
        "date": "2026-12-22",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "league": "Premier League",
        "market": "1X2",
        "selection": "Home",
        "odds": 2.0,
        "bookmaker": "ExampleBook",
    }

    path = tmp_path / "duplicates.csv"
    pd.DataFrame([row, row]).to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 1
    assert result.duplicate_rows == 1
    assert result.accepted_rows == 1


def test_does_not_treat_different_bookmakers_as_duplicates(
    tmp_path,
    collection_time,
):
    base = {
        "date": "2026-12-22",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "league": "Premier League",
        "market": "1X2",
        "selection": "Home",
        "odds": 2.0,
    }

    first = {**base, "bookmaker": "BookA"}
    second = {**base, "bookmaker": "BookB"}

    path = tmp_path / "different_books.csv"
    pd.DataFrame([first, second]).to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 2
    assert result.duplicate_rows == 0


def test_does_not_treat_different_selections_as_duplicates(
    tmp_path,
    collection_time,
):
    base = {
        "date": "2026-12-22",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "league": "Premier League",
        "market": "1X2",
        "odds": 2.0,
        "bookmaker": "ExampleBook",
    }

    home = {**base, "selection": "Home"}
    draw = {**base, "selection": "Draw"}

    path = tmp_path / "different_selections.csv"
    pd.DataFrame([home, draw]).to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    assert len(result.odds) == 2
    assert result.duplicate_rows == 0


def test_rejects_missing_required_columns(tmp_path, collection_time):
    path = tmp_path / "missing_columns.csv"
    pd.DataFrame(
        [{"home_team": "Arsenal", "away_team": "Chelsea"}]
    ).to_csv(path, index=False)

    with pytest.raises(OddsCollectionError):
        OddsCollector().collect(path, collected_at=collection_time)


def test_raises_error_for_missing_file(tmp_path, collection_time):
    path = tmp_path / "does_not_exist.csv"

    with pytest.raises(OddsCollectionError):
        OddsCollector().collect(path, collected_at=collection_time)


def test_rejects_non_csv_file(tmp_path, collection_time):
    path = tmp_path / "odds.txt"
    path.write_text("not a csv file", encoding="utf-8")

    with pytest.raises(OddsCollectionError):
        OddsCollector().collect(path, collected_at=collection_time)


def test_saves_accepted_odds_to_csv(valid_odds_csv, tmp_path, collection_time):
    result = OddsCollector().collect(
        valid_odds_csv,
        source_name="ExampleBook",
        collected_at=collection_time,
    )

    output = tmp_path / "processed_odds.csv"
    result.save_processed(output)

    assert output.exists()

    saved = pd.read_csv(output)

    assert len(saved) == 3
    assert "odds" in saved.columns
    assert "source" in saved.columns
    assert "collected_at" in saved.columns


def test_saves_rejected_records_to_csv(tmp_path, collection_time):
    data = pd.DataFrame(
        [
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "market": "1X2",
                "selection": "Home",
                "odds": 2.0,
            },
            {
                "date": "2026-12-22",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "market": "1X2",
                "selection": "Away",
                "odds": 0,
            },
        ]
    )

    path = tmp_path / "mixed_odds.csv"
    data.to_csv(path, index=False)

    result = OddsCollector().collect(path, collected_at=collection_time)

    output = tmp_path / "rejected_odds.csv"
    result.save_rejected(output)

    assert output.exists()

    saved = pd.read_csv(output)

    assert len(saved) == 1