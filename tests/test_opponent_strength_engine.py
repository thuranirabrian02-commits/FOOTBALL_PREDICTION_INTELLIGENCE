
from __future__ import annotations

import pandas as pd
import pytest

from python.fixture_analysis.opponent_strength_engine import (
    OpponentStrengthEngine,
    OpponentStrengthError,
    OpponentStrengthResult,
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
                "FTAG": 0,
            },
            {
                "Date": "2026-11-24",
                "HomeTeam": "Liverpool",
                "AwayTeam": "Arsenal",
                "FTHG": 2,
                "FTAG": 1,
            },
            {
                "Date": "2026-11-17",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Everton",
                "FTHG": 3,
                "FTAG": 0,
            },
            {
                "Date": "2026-11-10",
                "HomeTeam": "Newcastle",
                "AwayTeam": "Arsenal",
                "FTHG": 1,
                "FTAG": 1,
            },
            {
                "Date": "2026-11-03",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Tottenham",
                "FTHG": 2,
                "FTAG": 2,
            },
            {
                "Date": "2026-10-27",
                "HomeTeam": "Chelsea",
                "AwayTeam": "Liverpool",
                "FTHG": 0,
                "FTAG": 2,
            },
            {
                "Date": "2026-10-20",
                "HomeTeam": "Everton",
                "AwayTeam": "Newcastle",
                "FTHG": 0,
                "FTAG": 1,
            },
            {
                "Date": "2026-10-13",
                "HomeTeam": "Tottenham",
                "AwayTeam": "Chelsea",
                "FTHG": 1,
                "FTAG": 1,
            },
            {
                "Date": "2026-10-06",
                "HomeTeam": "Liverpool",
                "AwayTeam": "Everton",
                "FTHG": 3,
                "FTAG": 1,
            },
            {
                "Date": "2026-09-29",
                "HomeTeam": "Newcastle",
                "AwayTeam": "Tottenham",
                "FTHG": 2,
                "FTAG": 0,
            },
            {
                "Date": "2026-09-22",
                "HomeTeam": "Chelsea",
                "AwayTeam": "Newcastle",
                "FTHG": 1,
                "FTAG": 0,
            },
            {
                "Date": "2026-09-15",
                "HomeTeam": "Everton",
                "AwayTeam": "Tottenham",
                "FTHG": 1,
                "FTAG": 2,
            },
        ]
    )


@pytest.fixture
def engine():
    return OpponentStrengthEngine(
        max_matches=10,
        minimum_matches=3,
        recency_decay=0.90,
    )


def test_engine_initialization():
    assert isinstance(OpponentStrengthEngine(), OpponentStrengthEngine)


def test_invalid_max_matches():
    with pytest.raises(OpponentStrengthError):
        OpponentStrengthEngine(max_matches=0)


def test_invalid_minimum_matches():
    with pytest.raises(OpponentStrengthError):
        OpponentStrengthEngine(minimum_matches=0)


def test_minimum_matches_cannot_exceed_max_matches():
    with pytest.raises(OpponentStrengthError):
        OpponentStrengthEngine(max_matches=3, minimum_matches=4)


def test_invalid_recency_decay():
    with pytest.raises(OpponentStrengthError):
        OpponentStrengthEngine(recency_decay=1.5)


def test_analyze_returns_result(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert isinstance(result, OpponentStrengthResult)


def test_team_name_is_preserved(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.team == "Arsenal"


def test_correct_number_of_team_matches(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.matches_analyzed == 5


def test_correct_number_of_opponents(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.unique_opponents == 5


def test_opponent_strength_is_numeric(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert isinstance(result.average_opponent_strength, float)


def test_opponent_strength_is_non_negative(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.average_opponent_strength >= 0


def test_opponent_strength_is_finite(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert pd.notna(result.average_opponent_strength)
    assert result.average_opponent_strength != float("inf")


def test_opponent_attack_strength_is_available(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.average_opponent_attack_strength >= 0


def test_opponent_defense_strength_is_available(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.average_opponent_defense_strength >= 0


def test_team_goals_scored(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.team_goals_scored == 9


def test_team_goals_conceded(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.team_goals_conceded == 5


def test_average_goals_scored(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.avg_goals_scored == pytest.approx(1.8)


def test_average_goals_conceded(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.avg_goals_conceded == pytest.approx(1.0)


def test_home_matches(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.home_matches == 3


def test_away_matches(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.away_matches == 2


def test_home_average_goals_scored(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.home_avg_goals_scored == pytest.approx(7 / 3)


def test_away_average_goals_scored(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.away_avg_goals_scored == pytest.approx(1.0)


def test_strong_opponent_match_count(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.strong_opponent_matches >= 0


def test_weak_opponent_match_count(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.weak_opponent_matches >= 0


def test_opponent_adjusted_performance_is_available(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert isinstance(result.opponent_adjusted_performance, float)


def test_recency_weighted_opponent_strength(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.recency_weighted_opponent_strength >= 0


def test_data_sufficiency(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert result.sufficient_data is True


def test_insufficient_data():
    engine = OpponentStrengthEngine(
        max_matches=10,
        minimum_matches=3,
    )

    data = pd.DataFrame(
        [
            {
                "Date": "2026-12-01",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 0,
            }
        ]
    )

    result = engine.analyze(data, "Arsenal")
    assert result.sufficient_data is False


def test_unrelated_team_raises_error(engine, match_data):
    with pytest.raises(OpponentStrengthError):
        engine.analyze(match_data, "Barcelona")


def test_empty_dataframe_raises_error(engine):
    with pytest.raises(OpponentStrengthError):
        engine.analyze(pd.DataFrame(), "Arsenal")


def test_missing_required_column_raises_error(engine):
    data = pd.DataFrame(
        [
            {
                "Date": "2026-12-01",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
            }
        ]
    )

    with pytest.raises(OpponentStrengthError):
        engine.analyze(data, "Arsenal")


def test_negative_score_is_rejected(engine, match_data):
    data = match_data.copy()
    data.loc[0, "FTHG"] = -1

    with pytest.raises(OpponentStrengthError):
        engine.analyze(data, "Arsenal")


def test_invalid_date_is_rejected(engine, match_data):
    data = match_data.copy()
    data.loc[0, "Date"] = "invalid-date"

    with pytest.raises(OpponentStrengthError):
        engine.analyze(data, "Arsenal")


def test_duplicate_matches_are_removed(engine, match_data):
    data = pd.concat(
        [match_data, match_data.iloc[[0]]],
        ignore_index=True,
    )

    result = engine.analyze(data, "Arsenal")
    assert result.matches_analyzed == 5


def test_team_name_whitespace_is_normalized(engine, match_data):
    result = engine.analyze(match_data, "Arse nal")
    assert result.matches_analyzed == 5


def test_latest_matches_are_selected(match_data):
    engine = OpponentStrengthEngine(
        max_matches=3,
        minimum_matches=2,
    )

    result = engine.analyze(match_data, "Arsenal")

    assert result.matches_analyzed == 3
    assert result.matches.iloc[0]["Date"] == pd.Timestamp(
        "2026-12-01",
        tz="UTC",
    )


def test_data_quality_is_dictionary(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    assert isinstance(result.data_quality, dict)


def test_summary_returns_dictionary(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    summary = result.summary()

    assert isinstance(summary, dict)
    assert summary["team"] == "Arsenal"
    assert summary["matches_analyzed"] == 5


def test_summary_contains_opponent_strength(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")
    summary = result.summary()

    assert "average_opponent_strength" in summary
    assert "average_opponent_attack_strength" in summary
    assert "average_opponent_defense_strength" in summary
    assert "opponent_adjusted_performance" in summary
    assert "data_quality" in summary


def test_opponent_strength_breakdown_is_available(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert isinstance(result.opponent_breakdown, pd.DataFrame)
    assert len(result.opponent_breakdown) == 5


def test_opponent_strength_breakdown_has_opponent_names(
    engine,
    match_data,
):
    result = engine.analyze(match_data, "Arsenal")

    assert "opponent" in result.opponent_breakdown.columns


def test_recency_weighted_performance_is_finite(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert pd.notna(result.opponent_adjusted_performance)
    assert abs(result.opponent_adjusted_performance) != float("inf")
