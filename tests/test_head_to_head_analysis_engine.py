
import pandas as pd
import pytest

from python.fixture_analysis.head_to_head_analysis_engine import (
    HeadToHeadAnalysisEngine,
    HeadToHeadAnalysisError,
    HeadToHeadResult,
)

@pytest.fixture
def sample_matches():
    return pd.DataFrame([
        {"date": "2026-11-15", "home_team": "Arsenal", "away_team": "Chelsea", "home_goals": 2, "away_goals": 1},
        {"date": "2026-08-10", "home_team": "Chelsea", "away_team": "Arsenal", "home_goals": 1, "away_goals": 1},
        {"date": "2026-03-20", "home_team": "Arsenal", "away_team": "Chelsea", "home_goals": 3, "away_goals": 0},
        {"date": "2025-12-01", "home_team": "Chelsea", "away_team": "Arsenal", "home_goals": 2, "away_goals": 0},
        {"date": "2025-08-15", "home_team": "Arsenal", "away_team": "Chelsea", "home_goals": 2, "away_goals": 2},
    ])

def test_engine_import():
    assert HeadToHeadAnalysisEngine is not None
    assert HeadToHeadAnalysisError is not None
    assert HeadToHeadResult is not None

def test_analyse_returns_result(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert isinstance(result, HeadToHeadResult)

def test_identifies_all_head_to_head_matches(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.total_matches == 5

def test_counts_home_team_wins(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.home_team_wins == 2

def test_counts_draws(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.draws == 2

def test_counts_away_team_wins(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.away_team_wins == 1

def test_result_counts_equal_total_matches(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.home_team_wins + result.draws + result.away_team_wins == result.total_matches

def test_calculates_win_rates(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.home_team_win_rate == pytest.approx(0.4)
    assert result.draw_rate == pytest.approx(0.4)
    assert result.away_team_win_rate == pytest.approx(0.2)

def test_calculates_average_goals_from_each_team(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.average_home_team_goals == pytest.approx(1.6)
    assert result.average_away_team_goals == pytest.approx(1.2)
    
def test_counts_over_25_matches(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.over_2_5_count == 3

def test_counts_under_25_matches(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.under_2_5_count == 2

def test_counts_btts_yes(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.btts_yes_count == 3

def test_counts_btts_no(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.btts_no_count == 2

def test_calculates_over_25_rate(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.over_2_5_rate == pytest.approx(0.6)

def test_calculates_btts_rate(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.btts_yes_rate == pytest.approx(0.6)

def test_latest_matches_are_selected_first(sample_matches):
    result = HeadToHeadAnalysisEngine(max_matches=3).analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.total_matches == 3
    assert result.matches.iloc[0]["date"] == pd.Timestamp("2026-11-15")

def test_matches_are_sorted_newest_first(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    dates = result.matches["date"].tolist()
    assert dates == sorted(dates, reverse=True)

def test_calculates_recency_weighted_rates(sample_matches):
    result = HeadToHeadAnalysisEngine(recency_decay=0.85).analyze(sample_matches, "Arsenal", "Chelsea")
    assert 0 <= result.weighted_home_team_win_rate <= 1
    assert 0 <= result.weighted_draw_rate <= 1
    assert 0 <= result.weighted_away_team_win_rate <= 1
    total = result.weighted_home_team_win_rate + result.weighted_draw_rate + result.weighted_away_team_win_rate
    assert total == pytest.approx(1.0)

def test_calculates_weighted_goal_market_rates(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    assert 0 <= result.weighted_over_2_5_rate <= 1
    assert 0 <= result.weighted_btts_yes_rate <= 1

def test_recency_decay_must_be_valid():
    with pytest.raises(HeadToHeadAnalysisError):
        HeadToHeadAnalysisEngine(recency_decay=1.5)

def test_max_matches_must_be_positive():
    with pytest.raises(HeadToHeadAnalysisError):
        HeadToHeadAnalysisEngine(max_matches=0)

def test_identical_teams_are_rejected(sample_matches):
    with pytest.raises(HeadToHeadAnalysisError):
        HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Arsenal")

def test_missing_required_columns_are_rejected():
    data = pd.DataFrame({
        "date": ["2026-01-01"],
        "home_team": ["Arsenal"],
        "away_team": ["Chelsea"],
    })
    with pytest.raises(HeadToHeadAnalysisError):
        HeadToHeadAnalysisEngine().analyze(data, "Arsenal", "Chelsea")

def test_non_dataframe_input_is_rejected():
    with pytest.raises(HeadToHeadAnalysisError):
        HeadToHeadAnalysisEngine().analyze([], "Arsenal", "Chelsea")

def test_empty_dataframe_returns_zero_matches():
    columns = ["date", "home_team", "away_team", "home_goals", "away_goals"]
    result = HeadToHeadAnalysisEngine().analyze(pd.DataFrame(columns=columns), "Arsenal", "Chelsea")
    assert result.total_matches == 0
    assert result.sufficient_data is False

def test_unrelated_matches_are_excluded(sample_matches):
    extra = pd.DataFrame([{
        "date": "2026-12-01",
        "home_team": "Liverpool",
        "away_team": "Manchester City",
        "home_goals": 2,
        "away_goals": 0,
    }])
    data = pd.concat([sample_matches, extra], ignore_index=True)
    result = HeadToHeadAnalysisEngine().analyze(data, "Arsenal", "Chelsea")
    assert result.total_matches == 5

def test_team_matching_is_case_insensitive(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "arsenal", "CHELSEA")
    assert result.total_matches == 5

def test_sufficient_data_threshold(sample_matches):
    result = HeadToHeadAnalysisEngine(minimum_matches=3).analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.sufficient_data is True

def test_insufficient_data_is_flagged(sample_matches):
    result = HeadToHeadAnalysisEngine(minimum_matches=6).analyze(sample_matches, "Arsenal", "Chelsea")
    assert result.sufficient_data is False

def test_summary_returns_dictionary(sample_matches):
    result = HeadToHeadAnalysisEngine().analyze(sample_matches, "Arsenal", "Chelsea")
    summary = result.summary()
    assert isinstance(summary, dict)
    assert summary["total_matches"] == 5

def test_invalid_match_dates_are_excluded(sample_matches):
    data = sample_matches.copy()
    data.loc[0, "date"] = "invalid-date"
    result = HeadToHeadAnalysisEngine().analyze(data, "Arsenal", "Chelsea")
    assert result.total_matches == 4

def test_invalid_scores_are_excluded(sample_matches):
    data = sample_matches.copy()
    data.loc[0, "home_goals"] = -1
    result = HeadToHeadAnalysisEngine().analyze(data, "Arsenal", "Chelsea")
    assert result.total_matches == 4