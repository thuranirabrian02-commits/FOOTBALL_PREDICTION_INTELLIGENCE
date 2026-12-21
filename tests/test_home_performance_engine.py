
import pandas as pd
import pytest

from python.fixture_analysis.home_performance_engine import (
    HomePerformanceEngine,
    HomePerformanceError,
    HomePerformanceResult,
)

@pytest.fixture
def sample_matches():
    return pd.DataFrame(
        [
            {
                "date": "2026-12-10",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_goals": 3,
                "away_goals": 1,
                "half_time_home_goals": 2,
                "half_time_away_goals": 0,
            },
            {
                "date": "2026-11-20",
                "home_team": "Arsenal",
                "away_team": "Liverpool",
                "home_goals": 2,
                "away_goals": 2,
                "half_time_home_goals": 1,
                "half_time_away_goals": 1,
            },
            {
                "date": "2026-10-15",
                "home_team": "Arsenal",
                "away_team": "Everton",
                "home_goals": 0,
                "away_goals": 1,
                "half_time_home_goals": 0,
                "half_time_away_goals": 0,
            },
            {
                "date": "2026-09-10",
                "home_team": "Arsenal",
                "away_team": "Newcastle",
                "home_goals": 2,
                "away_goals": 0,
                "half_time_home_goals": 1,
                "half_time_away_goals": 0,
            },
            {
                "date": "2026-08-01",
                "home_team": "Arsenal",
                "away_team": "Tottenham",
                "home_goals": 1,
                "away_goals": 2,
                "half_time_home_goals": 0,
                "half_time_away_goals": 1,
            },
            {
                "date": "2026-07-01",
                "home_team": "Chelsea",
                "away_team": "Arsenal",
                "home_goals": 0,
                "away_goals": 2,
                "half_time_home_goals": 0,
                "half_time_away_goals": 1,
            },
        ]
    )

def test_engine_import():
    assert HomePerformanceEngine is not None
    assert HomePerformanceError is not None
    assert HomePerformanceResult is not None

def test_analyze_returns_result(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert isinstance(result, HomePerformanceResult)

def test_only_actual_home_matches_are_included(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.total_matches == 5
    assert (result.matches["home_team"] == "Arsenal").all()

def test_calculates_home_wins(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.wins == 2

def test_calculates_home_draws(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.draws == 1

def test_calculates_home_losses(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.losses == 2

def test_result_counts_equal_total_matches(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.wins + result.draws + result.losses == result.total_matches

def test_calculates_win_rate(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.win_rate == pytest.approx(0.4)

def test_calculates_draw_rate(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.draw_rate == pytest.approx(0.2)

def test_calculates_loss_rate(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.loss_rate == pytest.approx(0.4)

def test_calculates_average_goals_scored(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.average_goals_scored == pytest.approx(1.6)

def test_calculates_average_goals_conceded(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.average_goals_conceded == pytest.approx(1.2)

def test_counts_clean_sheets(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.clean_sheets == 1

def test_calculates_clean_sheet_rate(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.clean_sheet_rate == pytest.approx(0.2)

def test_counts_failed_to_score_matches(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.failed_to_score == 1

def test_calculates_failed_to_score_rate(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.failed_to_score_rate == pytest.approx(0.2)

def test_counts_over_1_5(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.over_1_5_count == 4

def test_counts_over_2_5(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.over_2_5_count == 3

def test_counts_over_3_5(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.over_3_5_count == 2

def test_calculates_over_2_5_rate(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.over_2_5_rate == pytest.approx(0.6)

def test_counts_btts_yes(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.btts_yes_count == 3

def test_counts_btts_no(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.btts_no_count == 2

def test_calculates_btts_rate(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.btts_yes_rate == pytest.approx(0.6)

def test_matches_are_sorted_newest_first(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.matches["date"].is_monotonic_decreasing

def test_max_matches_limits_sample_size(sample_matches):
    result = HomePerformanceEngine(max_matches=3).analyze(
        sample_matches, "Arsenal"
    )
    assert result.total_matches == 3

def test_latest_matches_are_selected_first(sample_matches):
    result = HomePerformanceEngine(max_matches=3).analyze(
        sample_matches, "Arsenal"
    )
    assert result.matches.iloc[0]["date"] == pd.Timestamp("2026-12-10")

def test_recency_weighted_win_rate(sample_matches):
    result = HomePerformanceEngine(
        recency_decay=0.85
    ).analyze(sample_matches, "Arsenal")
    assert 0 <= result.weighted_win_rate <= 1

def test_recency_decay_must_be_valid():
    with pytest.raises(HomePerformanceError):
        HomePerformanceEngine(recency_decay=0)

    with pytest.raises(HomePerformanceError):
        HomePerformanceEngine(recency_decay=1.1)

def test_max_matches_must_be_positive():
    with pytest.raises(HomePerformanceError):
        HomePerformanceEngine(max_matches=0)

def test_minimum_matches_must_be_positive():
    with pytest.raises(HomePerformanceError):
        HomePerformanceEngine(minimum_matches=0)

def test_identifies_sufficient_data(sample_matches):
    result = HomePerformanceEngine(
        minimum_matches=3
    ).analyze(sample_matches, "Arsenal")
    assert result.sufficient_data is True

def test_identifies_insufficient_data(sample_matches):
    result = HomePerformanceEngine(
        minimum_matches=10
    ).analyze(sample_matches, "Arsenal")
    assert result.sufficient_data is False

def test_empty_dataframe_returns_zero_matches():
    columns = [
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    ]
    result = HomePerformanceEngine().analyze(
        pd.DataFrame(columns=columns), "Arsenal"
    )
    assert result.total_matches == 0
    assert result.sufficient_data is False

def test_unrelated_teams_are_excluded(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Manchester City"
    )
    assert result.total_matches == 0

def test_team_matching_is_case_insensitive(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "arsenal"
    )
    assert result.total_matches == 5

def test_non_dataframe_input_is_rejected():
    with pytest.raises(HomePerformanceError):
        HomePerformanceEngine().analyze([], "Arsenal")

def test_empty_team_name_is_rejected(sample_matches):
    with pytest.raises(HomePerformanceError):
        HomePerformanceEngine().analyze(sample_matches, "")

def test_missing_required_columns_are_rejected():
    data = pd.DataFrame(
        {"date": ["2026-01-01"], "home_team": ["Arsenal"]}
    )
    with pytest.raises(HomePerformanceError):
        HomePerformanceEngine().analyze(data, "Arsenal")

def test_invalid_dates_are_excluded(sample_matches):
    data = sample_matches.copy()
    data.loc[0, "date"] = "invalid-date"

    result = HomePerformanceEngine().analyze(data, "Arsenal")
    assert result.total_matches == 4

def test_invalid_scores_are_excluded(sample_matches):
    data = sample_matches.copy()
    data.loc[0, "home_goals"] = -1

    result = HomePerformanceEngine().analyze(data, "Arsenal")
    assert result.total_matches == 4

def test_fractional_scores_are_excluded(sample_matches):
    data = sample_matches.copy()

    data["home_goals"] = data["home_goals"].astype(object)
    data.loc[0, "home_goals"] = 1.5

    result = HomePerformanceEngine().analyze(data, "Arsenal")
    assert result.total_matches == 4

def test_half_time_statistics_when_available(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert result.half_time_data_available is True
    assert result.average_first_half_goals_scored == pytest.approx(0.8)
    assert result.average_first_half_goals_conceded == pytest.approx(0.4)

def test_missing_half_time_columns_are_supported(sample_matches):
    data = sample_matches.drop(
        columns=["half_time_home_goals", "half_time_away_goals"]
    )

    result = HomePerformanceEngine().analyze(data, "Arsenal")
    assert result.half_time_data_available is False

def test_summary_returns_dictionary(sample_matches):
    result = HomePerformanceEngine().analyze(
        sample_matches, "Arsenal"
    )
    assert isinstance(result.summary(), dict)
    assert result.summary()["total_matches"] == 5