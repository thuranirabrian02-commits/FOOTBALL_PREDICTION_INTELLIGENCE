import pandas as pd
import pytest

from python.fixture_analysis.goals_trend_analysis_engine import (
    GoalsTrendAnalysisEngine,
    GoalsTrendAnalysisError,
    GoalsTrendResult,
)


@pytest.fixture
def historical_matches():
    return pd.DataFrame([
        {"date": "2026-12-10", "home_team": "Arsenal", "away_team": "Chelsea", "home_goals": 3, "away_goals": 1},
        {"date": "2026-12-05", "home_team": "Liverpool", "away_team": "Arsenal", "home_goals": 1, "away_goals": 2},
        {"date": "2026-11-30", "home_team": "Arsenal", "away_team": "Everton", "home_goals": 0, "away_goals": 0},
        {"date": "2026-11-20", "home_team": "Tottenham", "away_team": "Arsenal", "home_goals": 2, "away_goals": 1},
        {"date": "2026-11-15", "home_team": "Arsenal", "away_team": "Newcastle", "home_goals": 2, "away_goals": 0},
        {"date": "2026-11-01", "home_team": "Chelsea", "away_team": "Arsenal", "home_goals": 0, "away_goals": 1},
        {"date": "2026-10-25", "home_team": "Arsenal", "away_team": "Brighton", "home_goals": 2, "away_goals": 2},
        {"date": "2026-10-18", "home_team": "Manchester City", "away_team": "Arsenal", "home_goals": 3, "away_goals": 0},
        {"date": "2026-10-10", "home_team": "Arsena   l", "away_team": "West Ham", "home_goals": 4, "away_goals": 1},
        {"date": "2026-10-01", "home_team": "Aston Villa", "away_team": "Arsenal", "home_goals": 1, "away_goals": 1},
        {"date": "2026-09-20", "home_team": "Arsenal", "away_team": "Fulham", "home_goals": 1, "away_goals": 0},
    ])


def test_imports():
    assert GoalsTrendAnalysisEngine is not None
    assert GoalsTrendAnalysisError is not None
    assert GoalsTrendResult is not None


def test_engine_initializes_with_defaults():
    engine = GoalsTrendAnalysisEngine()
    assert engine.max_matches == 10
    assert engine.minimum_matches == 5
    assert engine.recency_decay == 0.85


def test_engine_accepts_custom_configuration():
    engine = GoalsTrendAnalysisEngine(max_matches=5, minimum_matches=3, recency_decay=0.90)
    assert engine.max_matches == 5
    assert engine.minimum_matches == 3
    assert engine.recency_decay == 0.90


@pytest.mark.parametrize("value", [0, -1, 1.5, "10", None])
def test_invalid_max_matches(value):
    with pytest.raises(GoalsTrendAnalysisError):
        GoalsTrendAnalysisEngine(max_matches=value)


@pytest.mark.parametrize("value", [0, -1, 1.5, "5", None])
def test_invalid_minimum_matches(value):
    with pytest.raises(GoalsTrendAnalysisError):
        GoalsTrendAnalysisEngine(minimum_matches=value)


@pytest.mark.parametrize("value", [0, -0.1, 1.1, "0.85", None])
def test_invalid_recency_decay(value):
    with pytest.raises(GoalsTrendAnalysisError):
        GoalsTrendAnalysisEngine(recency_decay=value)


def test_analyze_returns_result(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert isinstance(result, GoalsTrendResult)


def test_analyzes_only_requested_team(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.team == "Arsenal"
    assert result.total_matches == 10


def test_uses_most_recent_matches(historical_matches):
    result = GoalsTrendAnalysisEngine(max_matches=5).analyze(historical_matches, "Arsenal")
    assert result.total_matches == 5


def test_matches_are_ordered_newest_first(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.matches.iloc[0]["date"] == pd.Timestamp("2026-12-10")
    assert result.matches.iloc[-1]["date"] == pd.Timestamp("2026-10-01")


def test_calculates_goals_scored_and_conceded(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.goals_scored == 16
    assert result.goals_conceded == 11
    assert result.average_goals_scored == pytest.approx(1.6)
    assert result.average_goals_conceded == pytest.approx(1.1)


def test_calculates_total_match_goals(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.total_goals == 27
    assert result.average_total_goals == pytest.approx(2.7)


def test_calculates_over_15(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.over_15 == 8
    assert result.over_15_rate == pytest.approx(0.8)


def test_calculates_over_25(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.over_25 == 6
    assert result.over_25_rate == pytest.approx(0.6)


def test_calculates_over_35(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.over_35 == 3
    assert result.over_35_rate == pytest.approx(0.3)


def test_calculates_under_25(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.under_25 == 4
    assert result.under_25_rate == pytest.approx(0.4)


def test_calculates_btts(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.btts_yes == 6
    assert result.btts_no == 4
    assert result.btts_rate == pytest.approx(0.6)


def test_calculates_clean_sheets(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.clean_sheets == 3
    assert result.clean_sheet_rate == pytest.approx(0.3)


def test_calculates_failed_to_score(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.failed_to_score == 2
    assert result.failed_to_score_rate == pytest.approx(0.2)


def test_calculates_home_and_away_goal_averages(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.home_matches == 5
    assert result.away_matches == 5
    assert result.home_average_goals_scored == pytest.approx(2.2)
    assert result.home_average_goals_conceded == pytest.approx(0.8)
    assert result.away_average_goals_scored == pytest.approx(1.0)
    assert result.away_average_goals_conceded == pytest.approx(1.4)


def test_calculates_home_and_away_total_goal_averages(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.home_average_total_goals == pytest.approx(3.0)
    assert result.away_average_total_goals == pytest.approx(2.4)

def test_calculates_recency_weighted_goal_averages(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.weighted_average_goals_scored > 0
    assert result.weighted_average_goals_conceded >= 0
    assert result.weighted_average_total_goals > 0


def test_calculates_goal_consistency(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert result.goals_scored_std >= 0
    assert result.total_goals_std >= 0


def test_case_insensitive_team_matching(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "arsenal")
    assert result.team == "Arsenal"
    assert result.total_matches == 10


def test_empty_team_name_raises_error(historical_matches):
    with pytest.raises(GoalsTrendAnalysisError):
        GoalsTrendAnalysisEngine().analyze(historical_matches, "")


def test_non_dataframe_raises_error():
    with pytest.raises(GoalsTrendAnalysisError):
        GoalsTrendAnalysisEngine().analyze([], "Arsenal")


@pytest.mark.parametrize("missing_column", ["date", "home_team", "away_team", "home_goals", "away_goals"])
def test_missing_required_column_raises_error(historical_matches, missing_column):
    data = historical_matches.drop(columns=[missing_column])
    with pytest.raises(GoalsTrendAnalysisError):
        GoalsTrendAnalysisEngine().analyze(data, "Arsenal")


def test_empty_dataframe_returns_empty_result():
    data = pd.DataFrame(columns=["date", "home_team", "away_team", "home_goals", "away_goals"])
    result = GoalsTrendAnalysisEngine().analyze(data, "Arsenal")
    assert result.total_matches == 0
    assert result.sufficient_data is False


def test_insufficient_matches_flag(historical_matches):
    result = GoalsTrendAnalysisEngine(minimum_matches=15).analyze(historical_matches, "Arsenal")
    assert result.sufficient_data is False


def test_sufficient_matches_flag(historical_matches):
    result = GoalsTrendAnalysisEngine(minimum_matches=5).analyze(historical_matches, "Arsenal")
    assert result.sufficient_data is True


def test_result_contains_data_quality(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    assert isinstance(result.data_quality, dict)
    assert "total_matches" in result.data_quality
    assert "minimum_matches" in result.data_quality
    assert "sufficient_data" in result.data_quality


def test_summary_returns_dictionary(historical_matches):
    result = GoalsTrendAnalysisEngine().analyze(historical_matches, "Arsenal")
    summary = result.summary()
    assert isinstance(summary, dict)
    assert summary["team"] == "Arsenal"
    assert summary["total_matches"] == 10
    assert "total_goals" in summary
    assert "over_25_rate" in summary
    assert "btts_rate" in summary
    assert "data_quality" in summary


def test_invalid_dates_are_excluded():
    data = pd.DataFrame([
        {"date": "2026-12-10", "home_team": "Arsenal", "away_team": "Chelsea", "home_goals": 2, "away_goals": 0},
        {"date": "invalid", "home_team": "Liverpool", "away_team": "Arsenal", "home_goals": 1, "away_goals": 1},
    ])
    result = GoalsTrendAnalysisEngine(minimum_matches=1).analyze(data, "Arsenal")
    assert result.total_matches == 1


def test_invalid_scores_are_excluded():
    data = pd.DataFrame([
        {"date": "2026-12-10", "home_team": "Arsenal", "away_team": "Chelsea", "home_goals": 2, "away_goals": 0},
        {"date": "2026-12-05", "home_team": "Liverpool", "away_team": "Arsenal", "home_goals": -1, "away_goals": 1},
    ])
    result = GoalsTrendAnalysisEngine(minimum_matches=1).analyze(data, "Arsenal")
    assert result.total_matches == 1


def test_duplicate_matches_are_not_counted_twice():
    data = pd.DataFrame([
        {"date": "2026-12-10", "home_team": "Arsenal", "away_team": "Chelsea", "home_goals": 2, "away_goals": 0},
        {"date": "2026-12-10", "home_team": "Arsenal", "away_team": "Chelsea", "home_goals": 2, "away_goals": 0},
    ])
    result = GoalsTrendAnalysisEngine(minimum_matches=1).analyze(data, "Arsenal")
    assert result.total_matches == 1
