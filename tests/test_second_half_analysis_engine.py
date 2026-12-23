
from __future__ import annotations

import pandas as pd
import pytest

from python.fixture_analysis.second_half_analysis_engine import (
    SecondHalfAnalysisEngine,
    SecondHalfAnalysisError,
    SecondHalfAnalysisResult,
)


@pytest.fixture
def match_data():
    return pd.DataFrame(
        [
            {
                "Date": "2026-12-01",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 1,
                "HTHG": 1,
                "HTAG": 0,
            },
            {
                "Date": "2026-11-25",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Liverpool",
                "FTHG": 1,
                "FTAG": 0,
                "HTHG": 0,
                "HTAG": 0,
            },
            {
                "Date": "2026-11-18",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Everton",
                "FTHG": 3,
                "FTAG": 2,
                "HTHG": 2,
                "HTAG": 1,
            },
            {
                "Date": "2026-11-11",
                "HomeTeam": "Chelsea",
                "AwayTeam": "Arsenal",
                "FTHG": 0,
                "FTAG": 2,
                "HTHG": 0,
                "HTAG": 1,
            },
            {
                "Date": "2026-11-04",
                "HomeTeam": "Liverpool",
                "AwayTeam": "Arsenal",
                "FTHG": 2,
                "FTAG": 2,
                "HTHG": 1,
                "HTAG": 1,
            },
            {
                "Date": "2026-10-28",
                "HomeTeam": "Everton",
                "AwayTeam": "Arsenal",
                "FTHG": 1,
                "FTAG": 1,
                "HTHG": 0,
                "HTAG": 0,
            },
            {
                "Date": "2026-12-02",
                "HomeTeam": "Manchester City",
                "AwayTeam": "Chelsea",
                "FTHG": 3,
                "FTAG": 0,
                "HTHG": 2,
                "HTAG": 0,
            },
        ]
    )


@pytest.fixture
def engine():
    return SecondHalfAnalysisEngine(
        max_matches=10,
        minimum_matches=5,
        recency_decay=0.90,
    )


def test_engine_initialization():
    result = SecondHalfAnalysisEngine()
    assert isinstance(result, SecondHalfAnalysisEngine)


def test_invalid_max_matches():
    with pytest.raises(SecondHalfAnalysisError):
        SecondHalfAnalysisEngine(max_matches=0)


def test_invalid_minimum_matches():
    with pytest.raises(SecondHalfAnalysisError):
        SecondHalfAnalysisEngine(minimum_matches=0)


def test_minimum_matches_cannot_exceed_max_matches():
    with pytest.raises(SecondHalfAnalysisError):
        SecondHalfAnalysisEngine(max_matches=5, minimum_matches=6)


def test_invalid_recency_decay():
    with pytest.raises(SecondHalfAnalysisError):
        SecondHalfAnalysisEngine(recency_decay=1.5)


def test_analyze_returns_result(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert isinstance(result, SecondHalfAnalysisResult)


def test_team_name_is_preserved(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.team == "Arsenal"


def test_correct_number_of_matches(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.matches_analyzed == 6


def test_second_half_goals_scored(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.second_half_goals_scored == 6


def test_second_half_goals_conceded(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.second_half_goals_conceded == 4


def test_average_second_half_goals_scored(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.avg_second_half_goals_scored == pytest.approx(1.0)


def test_average_second_half_goals_conceded(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.avg_second_half_goals_conceded == pytest.approx(4 / 6)


def test_total_second_half_goals(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.total_second_half_goals == 10


def test_average_second_half_total_goals(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.avg_second_half_total_goals == pytest.approx(10 / 6)


def test_over_0_5_rate(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.over_0_5_rate == pytest.approx(1.0)


def test_over_1_5_rate(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.over_1_5_rate == pytest.approx(4 / 6)


def test_over_2_5_rate(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.over_2_5_rate == pytest.approx(0.0)


def test_under_0_5_rate(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.under_0_5_rate == pytest.approx(0.0)


def test_under_1_5_rate(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.under_1_5_rate == pytest.approx(2 / 6)


def test_second_half_btts_rate(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.second_half_btts_rate == pytest.approx(4 / 6)


def test_second_half_clean_sheets(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.second_half_clean_sheets == 2


def test_second_half_failed_to_score(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.second_half_failed_to_score == 0


def test_home_matches_count(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.home_matches == 3


def test_away_matches_count(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.away_matches == 3


def test_home_average_second_half_goals_scored(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.home_avg_second_half_goals_scored == pytest.approx(1.0)


def test_away_average_second_half_goals_scored(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.away_avg_second_half_goals_scored == pytest.approx(1.0)


def test_home_average_second_half_goals_conceded(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.home_avg_second_half_goals_conceded == pytest.approx(2 / 3)


def test_away_average_second_half_goals_conceded(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.away_avg_second_half_goals_conceded == pytest.approx(2 / 3)


def test_leading_after_second_half_count(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.leading_after_second_half == 4


def test_drawing_after_second_half_count(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.drawing_after_second_half == 2


def test_trailing_after_second_half_count(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.trailing_after_second_half == 0


def test_data_sufficiency(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.sufficient_data is True


def test_insufficient_data():
    engine = SecondHalfAnalysisEngine(
        max_matches=10,
        minimum_matches=5,
    )

    data = pd.DataFrame(
        [
            {
                "Date": "2026-12-01",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 1,
                "HTHG": 1,
                "HTAG": 0,
            }
        ]
    )

    result = engine.analyze(data, "Arsenal")
    assert result.sufficient_data is False


def test_unrelated_team_raises_error(engine, match_data):
    with pytest.raises(SecondHalfAnalysisError):
        engine.analyze(match_data, "Barcelona")


def test_empty_dataframe_raises_error(engine):
    with pytest.raises(SecondHalfAnalysisError):
        engine.analyze(pd.DataFrame(), "Arsenal")


def test_missing_required_column_raises_error(engine):
    data = pd.DataFrame(
        [
            {
                "Date": "2026-12-01",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 1,
                "HTHG": 1,
            }
        ]
    )

    with pytest.raises(SecondHalfAnalysisError):
        engine.analyze(data, "Arsenal")


def test_negative_full_time_score_is_rejected(engine, match_data):
    data = match_data.copy()
    data.loc[0, "FTHG"] = -1

    with pytest.raises(SecondHalfAnalysisError):
        engine.analyze(data, "Arsenal")


def test_negative_half_time_score_is_rejected(engine, match_data):
    data = match_data.copy()
    data.loc[0, "HTHG"] = -1

    with pytest.raises(SecondHalfAnalysisError):
        engine.analyze(data, "Arsenal")


def test_full_time_score_cannot_be_less_than_half_time_score(
    engine, match_data
):
    data = match_data.copy()
    data.loc[0, "FTHG"] = 0

    with pytest.raises(SecondHalfAnalysisError):
        engine.analyze(data, "Arsenal")


def test_duplicate_matches_are_removed(engine, match_data):
    data = pd.concat(
        [match_data, match_data.iloc[[0]]],
        ignore_index=True,
    )

    result = engine.analyze(data, "Arsenal")
    assert result.matches_analyzed == 6


def test_team_name_whitespace_is_normalized(engine, match_data):
    result = engine.analyze(match_data, "Arse nal")
    assert result.matches_analyzed == 6


def test_latest_matches_are_selected(match_data):
    engine = SecondHalfAnalysisEngine(
        max_matches=3,
        minimum_matches=2,
    )

    result = engine.analyze(match_data, "Arsenal")

    assert result.matches_analyzed == 3
    assert result.matches.iloc[0]["Date"] == pd.Timestamp(
        "2026-12-01",
        tz="UTC",
    )


def test_data_quality_is_a_dictionary(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert isinstance(result.data_quality, dict)


def test_summary_returns_dictionary(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    summary = result.summary()

    assert isinstance(summary, dict)
    assert summary["team"] == "Arsenal"
    assert summary["matches_analyzed"] == 6


def test_summary_contains_second_half_statistics(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    summary = result.summary()

    assert "second_half_goals_scored" in summary
    assert "second_half_goals_conceded" in summary
    assert "total_second_half_goals" in summary
    assert "data_quality" in summary


def test_recency_weighted_goals_scored(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.recency_weighted_goals_scored == pytest.approx(1.0)


def test_recency_weighted_goals_conceded(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.recency_weighted_goals_conceded > 0

