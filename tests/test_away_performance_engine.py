
import pandas as pd
import pytest

from python.fixture_analysis.away_performance_engine import (
    AwayPerformanceEngine,
    AwayPerformanceError,
    AwayPerformanceResult,
)


@pytest.fixture
def sample_matches():
    return pd.DataFrame(
        [
            {
                "date": "2026-12-10",
                "home_team": "Chelsea",
                "away_team": "Arsenal",
                "home_goals": 1,
                "away_goals": 3,
                "half_time_home_goals": 0,
                "half_time_away_goals": 2,
            },
            {
                "date": "2026-11-20",
                "home_team": "Liverpool",
                "away_team": "Arsenal",
                "home_goals": 2,
                "away_goals": 2,
                "half_time_home_goals": 1,
                "half_time_away_goals": 1,
            },
            {
                "date": "2026-10-15",
                "home_team": "Everton",
                "away_team": "Arsenal",
                "home_goals": 1,
                "away_goals": 0,
                "half_time_home_goals": 0,
                "half_time_away_goals": 0,
            },
            {
                "date": "2026-09-10",
                "home_team": "Newcastle",
                "away_team": "Arsenal",
                "home_goals": 0,
                "away_goals": 2,
                "half_time_home_goals": 0,
                "half_time_away_goals": 1,
            },
            {
                "date": "2026-08-01",
                "home_team": "Tottenham",
                "away_team": "Arsenal",
                "home_goals": 2,
                "away_goals": 1,
                "half_time_home_goals": 1,
                "half_time_away_goals": 0,
            },
            {
                "date": "2026-07-01",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_goals": 2,
                "away_goals": 0,
                "half_time_home_goals": 1,
                "half_time_away_goals": 0,
            },
        ]
    )


def test_engine_import():
    assert AwayPerformanceEngine is not None


def test_result_class_import():
    assert AwayPerformanceResult is not None


def test_error_class_import():
    assert AwayPerformanceError is not None


def test_analyze_returns_result(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert isinstance(result, AwayPerformanceResult)


def test_only_actual_away_matches_are_analyzed(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.total_matches == 5


def test_arsenal_away_wins(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.wins == 2


def test_arsenal_away_draws(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.draws == 1


def test_arsenal_away_losses(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.losses == 2


def test_away_win_rate(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.win_rate == pytest.approx(0.4)


def test_away_draw_rate(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.draw_rate == pytest.approx(0.2)


def test_away_loss_rate(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.loss_rate == pytest.approx(0.4)


def test_average_away_goals_scored(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.average_goals_scored == pytest.approx(1.6)


def test_average_away_goals_conceded(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.average_goals_conceded == pytest.approx(1.2)


def test_away_clean_sheets(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.clean_sheets == 1


def test_away_clean_sheet_rate(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.clean_sheet_rate == pytest.approx(0.2)


def test_away_failed_to_score(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.failed_to_score == 1


def test_away_failed_to_score_rate(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.failed_to_score_rate == pytest.approx(0.2)


def test_over_1_5_count(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.over_1_5_count == 4


def test_over_2_5_count(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.over_2_5_count == 3


def test_over_3_5_count(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.over_3_5_count == 2


def test_over_2_5_rate(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.over_2_5_rate == pytest.approx(0.6)


def test_btts_yes_count(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.btts_yes_count == 3


def test_btts_no_count(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.btts_no_count == 2


def test_btts_yes_rate(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.btts_yes_rate == pytest.approx(0.6)


def test_matches_are_sorted_newest_first(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    dates = pd.to_datetime(result.matches["date"])
    assert dates.is_monotonic_decreasing


def test_max_matches_limit(sample_matches):
    engine = AwayPerformanceEngine(max_matches=3)
    result = engine.analyze(sample_matches, "Arsenal")
    assert result.total_matches == 3


def test_recency_weighted_win_rate(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert 0 <= result.weighted_win_rate <= 1


def test_invalid_max_matches():
    with pytest.raises(AwayPerformanceError):
        AwayPerformanceEngine(max_matches=0)


def test_invalid_recency_decay():
    with pytest.raises(AwayPerformanceError):
        AwayPerformanceEngine(recency_decay=1.5)


def test_invalid_minimum_matches():
    with pytest.raises(AwayPerformanceError):
        AwayPerformanceEngine(minimum_matches=0)


def test_sufficient_data_true(sample_matches):
    result = AwayPerformanceEngine(minimum_matches=5).analyze(
        sample_matches, "Arsenal"
    )
    assert result.sufficient_data is True


def test_sufficient_data_false(sample_matches):
    result = AwayPerformanceEngine(minimum_matches=6).analyze(
        sample_matches, "Arsenal"
    )
    assert result.sufficient_data is False


def test_empty_dataframe():
    data = pd.DataFrame(
        columns=[
            "date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
        ]
    )
    result = AwayPerformanceEngine().analyze(data, "Arsenal")
    assert result.total_matches == 0


def test_unrelated_team_returns_no_matches(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Manchester City")
    assert result.total_matches == 0


def test_case_insensitive_team_matching(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "arsenal")
    assert result.total_matches == 5


def test_invalid_dataframe_type():
    with pytest.raises(AwayPerformanceError):
        AwayPerformanceEngine().analyze([], "Arsenal")


def test_invalid_team_name(sample_matches):
    with pytest.raises(AwayPerformanceError):
        AwayPerformanceEngine().analyze(sample_matches, "")


def test_missing_required_columns():
    data = pd.DataFrame(
        {
            "date": ["2026-12-10"],
            "home_team": ["Chelsea"],
            "away_team": ["Arsenal"],
        }
    )
    with pytest.raises(AwayPerformanceError):
        AwayPerformanceEngine().analyze(data, "Arsenal")


def test_invalid_dates_are_excluded(sample_matches):
    data = sample_matches.copy()
    data.loc[0, "date"] = "not-a-date"
    result = AwayPerformanceEngine().analyze(data, "Arsenal")
    assert result.total_matches == 4


def test_negative_scores_are_excluded(sample_matches):
    data = sample_matches.copy()
    data.loc[0, "away_goals"] = -1
    result = AwayPerformanceEngine().analyze(data, "Arsenal")
    assert result.total_matches == 4


def test_fractional_scores_are_excluded(sample_matches):
    data = sample_matches.copy()
    data["away_goals"] = data["away_goals"].astype(object)
    data.loc[0, "away_goals"] = 1.5
    result = AwayPerformanceEngine().analyze(data, "Arsenal")
    assert result.total_matches == 4


def test_half_time_data_available(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.half_time_data_available is True


def test_average_first_half_away_goals_scored(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.average_first_half_goals_scored == pytest.approx(0.8)


def test_average_first_half_away_goals_conceded(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert result.average_first_half_goals_conceded == pytest.approx(0.4)


def test_summary_returns_dictionary(sample_matches):
    result = AwayPerformanceEngine().analyze(sample_matches, "Arsenal")
    assert isinstance(result.summary(), dict)
