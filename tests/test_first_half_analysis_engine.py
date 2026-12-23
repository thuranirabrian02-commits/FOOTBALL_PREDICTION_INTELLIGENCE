from __future__ import annotations

import pandas as pd
import pytest

from python.fixture_analysis.first_half_analysis_engine import (
    FirstHalfAnalysisEngine,
    FirstHalfAnalysisError,
    FirstHalfAnalysisResult,
)


@pytest.fixture
def sample_matches():
    return pd.DataFrame(
        [
            # Arsenal playing at home
            {"Date": "2026-12-01", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea",
             "HTHG": 1, "HTAG": 0, "FTHG": 2, "FTAG": 0},
            {"Date": "2026-11-25", "HomeTeam": "Arsenal", "AwayTeam": "Liverpool",
             "HTHG": 0, "HTAG": 0, "FTHG": 1, "FTAG": 1},
            {"Date": "2026-11-18", "HomeTeam": "Arsenal", "AwayTeam": "Everton",
             "HTHG": 2, "HTAG": 1, "FTHG": 3, "FTAG": 1},
            {"Date": "2026-11-10", "HomeTeam": "Arsenal", "AwayTeam": "Newcastle",
             "HTHG": 0, "HTAG": 1, "FTHG": 0, "FTAG": 2},
            {"Date": "2026-11-02", "HomeTeam": "Arsenal", "AwayTeam": "Tottenham",
             "HTHG": 1, "HTAG": 1, "FTHG": 2, "FTAG": 2},

            # Arsenal playing away
            {"Date": "2026-10-25", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal",
             "HTHG": 0, "HTAG": 1, "FTHG": 0, "FTAG": 2},
            {"Date": "2026-10-18", "HomeTeam": "Liverpool", "AwayTeam": "Arsenal",
             "HTHG": 1, "HTAG": 1, "FTHG": 2, "FTAG": 2},
            {"Date": "2026-10-10", "HomeTeam": "Everton", "AwayTeam": "Arsenal",
             "HTHG": 0, "HTAG": 0, "FTHG": 1, "FTAG": 1},
            {"Date": "2026-10-03", "HomeTeam": "Newcastle", "AwayTeam": "Arsenal",
             "HTHG": 2, "HTAG": 0, "FTHG": 2, "FTAG": 1},
            {"Date": "2026-09-26", "HomeTeam": "Tottenham", "AwayTeam": "Arsenal",
             "HTHG": 1, "HTAG": 2, "FTHG": 1, "FTAG": 3},

            # Unrelated fixture; must not affect Arsenal's statistics
            {"Date": "2026-09-20", "HomeTeam": "Manchester City", "AwayTeam": "Chelsea",
             "HTHG": 2, "HTAG": 0, "FTHG": 3, "FTAG": 0},
        ]
    )


@pytest.fixture
def engine():
    return FirstHalfAnalysisEngine(
        max_matches=10,
        minimum_matches=5,
        recency_decay=0.90,
    )


def test_engine_can_be_created():
    assert FirstHalfAnalysisEngine() is not None


def test_engine_returns_correct_result_type(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert isinstance(result, FirstHalfAnalysisResult)


def test_correct_team_is_analyzed(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.team == "Arsenal"


def test_unrelated_matches_are_excluded(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.matches_analyzed == 10


def test_latest_matches_are_selected(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.matches.iloc[0]["Date"] == pd.Timestamp("2026-12-01", tz="UTC")


def test_first_half_goals_scored(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.first_half_goals_scored == 8


def test_first_half_goals_conceded(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.first_half_goals_conceded == 7


def test_average_first_half_goals_scored(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.avg_first_half_goals_scored == pytest.approx(0.8)


def test_average_first_half_goals_conceded(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.avg_first_half_goals_conceded == pytest.approx(0.7)


def test_first_half_total_goals(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.total_first_half_goals == 15


def test_average_first_half_total_goals(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.avg_first_half_total_goals == pytest.approx(1.5)


def test_over_half_time_0_5(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.over_0_5_rate == pytest.approx(0.8)


def test_over_half_time_1_5(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.over_1_5_rate == pytest.approx(0.5)


def test_over_half_time_2_5(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.over_2_5_rate == pytest.approx(0.2)


def test_under_half_time_0_5(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.under_0_5_rate == pytest.approx(0.2)


def test_under_half_time_1_5(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.under_1_5_rate == pytest.approx(0.5)


def test_first_half_btts_rate(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.first_half_btts_rate == pytest.approx(0.4)


def test_first_half_clean_sheets(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.first_half_clean_sheets == 4


def test_first_half_failed_to_score(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.first_half_failed_to_score == 4


def test_home_and_away_counts(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.home_matches == 5
    assert result.away_matches == 5


def test_home_first_half_goals_scored(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.home_avg_first_half_goals_scored == pytest.approx(0.8)


def test_away_first_half_goals_scored(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.away_avg_first_half_goals_scored == pytest.approx(0.8)


def test_home_first_half_goals_conceded(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.home_avg_first_half_goals_conceded == pytest.approx(0.6)


def test_away_first_half_goals_conceded(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.away_avg_first_half_goals_conceded == pytest.approx(0.8)


def test_leading_at_half_time_count(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.leading_at_half_time == 4


def test_drawing_at_half_time_count(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.drawing_at_half_time == 4


def test_trailing_at_half_time_count(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.trailing_at_half_time == 2


def test_half_time_result_rates_sum_to_one(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    total = (
        result.leading_at_half_time_rate
        + result.drawing_at_half_time_rate
        + result.trailing_at_half_time_rate
    )
    assert total == pytest.approx(1.0)


def test_sufficient_data_is_detected(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.sufficient_data is True


def test_insufficient_data_is_detected(sample_matches):
    engine = FirstHalfAnalysisEngine(
        max_matches=10,
        minimum_matches=15,
    )
    result = engine.analyze("Arsenal", sample_matches)
    assert result.sufficient_data is False


def test_data_quality_is_a_dictionary(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert isinstance(result.data_quality, dict)


def test_result_contains_analyzed_matches(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert isinstance(result.matches, pd.DataFrame)
    assert len(result.matches) == 10


def test_summary_returns_dictionary(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert isinstance(result.summary(), dict)


def test_summary_contains_first_half_statistics(engine, sample_matches):
    summary = engine.analyze("Arsenal", sample_matches).summary()
    assert "first_half_goals_scored" in summary
    assert "first_half_goals_conceded" in summary
    assert "over_0_5_rate" in summary
    assert "over_1_5_rate" in summary
    assert "first_half_btts_rate" in summary
    assert "data_quality" in summary


@pytest.mark.parametrize("team", ["", " ", None])
def test_invalid_team_raises_error(engine, sample_matches, team):
    with pytest.raises(FirstHalfAnalysisError):
        engine.analyze(team, sample_matches)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_max_matches_raises_error(value):
    with pytest.raises(FirstHalfAnalysisError):
        FirstHalfAnalysisEngine(max_matches=value)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_minimum_matches_raises_error(value):
    with pytest.raises(FirstHalfAnalysisError):
        FirstHalfAnalysisEngine(minimum_matches=value)


@pytest.mark.parametrize("value", [0, -0.1, 1, 1.5, True, None])
def test_invalid_recency_decay_raises_error(value):
    with pytest.raises(FirstHalfAnalysisError):
        FirstHalfAnalysisEngine(recency_decay=value)


def test_empty_dataframe_raises_error(engine):
    with pytest.raises(FirstHalfAnalysisError):
        engine.analyze("Arsenal", pd.DataFrame())


def test_missing_half_time_columns_raise_error(engine):
    data = pd.DataFrame(
        [{"Date": "2026-12-01", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea"}]
    )
    with pytest.raises(FirstHalfAnalysisError):
        engine.analyze("Arsenal", data)


def test_missing_team_matches_raise_error(engine, sample_matches):
    with pytest.raises(FirstHalfAnalysisError):
        engine.analyze("Real Madrid", sample_matches)


def test_invalid_half_time_scores_are_excluded(engine, sample_matches):
    data = sample_matches.copy()
    data.loc[0, "HTHG"] = -1

    result = engine.analyze("Arsenal", data)
    assert result.matches_analyzed == 9


def test_duplicate_fixtures_are_removed(engine, sample_matches):
    data = pd.concat(
        [sample_matches, sample_matches.iloc[[0]]],
        ignore_index=True,
    )
    result = engine.analyze("Arsenal", data)
    assert result.matches_analyzed == 10


def test_team_name_whitespace_is_normalized(engine, sample_matches):
    data = sample_matches.copy()
    data.loc[0, "HomeTeam"] = "Arsena   l"

    result = engine.analyze("Arsenal", data)
    assert result.matches_analyzed == 10


def test_invalid_dataframe_type_raises_error(engine):
    with pytest.raises(FirstHalfAnalysisError):
        engine.analyze("Arsenal", [{"HomeTeam": "Arsenal"}])


def test_recency_weighted_goals_scored_is_available(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.recency_weighted_avg_goals_scored >= 0


def test_recency_weighted_goals_conceded_is_available(engine, sample_matches):
    result = engine.analyze("Arsenal", sample_matches)
    assert result.recency_weighted_avg_goals_conceded >= 0
