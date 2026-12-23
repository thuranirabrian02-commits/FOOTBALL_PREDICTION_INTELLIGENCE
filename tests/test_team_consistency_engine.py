
import numpy as np
import pandas as pd
import pytest

from python.fixture_analysis.team_consistency_engine import (
    TeamConsistencyEngine,
    TeamConsistencyError,
    TeamConsistencyResult,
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
                "HomeTeam": "Arsenal",
                "AwayTeam": "Man City",
                "FTHG": 0,
                "FTAG": 1,
            },
            {
                "Date": "2026-10-20",
                "HomeTeam": "Chelsea",
                "AwayTeam": "Liverpool",
                "FTHG": 1,
                "FTAG": 2,
            },
        ]
    )


@pytest.fixture
def engine():
    return TeamConsistencyEngine(
        max_matches=10,
        minimum_matches=3,
        recency_decay=0.90,
    )


def test_engine_initializes_with_valid_settings():
    instance = TeamConsistencyEngine(
        max_matches=10,
        minimum_matches=3,
        recency_decay=0.90,
    )

    assert instance.max_matches == 10
    assert instance.minimum_matches == 3
    assert instance.recency_decay == 0.90


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_matches": 0},
        {"max_matches": -1},
        {"minimum_matches": 0},
        {"minimum_matches": -1},
        {"recency_decay": 0},
        {"recency_decay": 1.1},
    ],
)
def test_invalid_constructor_settings_raise_error(kwargs):
    with pytest.raises(TeamConsistencyError):
        TeamConsistencyEngine(**kwargs)


def test_analyze_returns_expected_result_type(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert isinstance(result, TeamConsistencyResult)


def test_analyze_returns_six_arsenal_matches(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert len(result.matches) == 6


def test_total_matches_are_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.total_matches == 6


def test_win_draw_loss_counts_are_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.wins == 2
    assert result.draws == 2
    assert result.losses == 2


def test_points_and_points_per_game_are_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.total_points == 8
    assert result.points_per_game == pytest.approx(8 / 6)


def test_goals_scored_and_conceded_are_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.total_goals_scored == 9
    assert result.total_goals_conceded == 6


def test_average_goals_are_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.average_goals_scored == pytest.approx(1.5)
    assert result.average_goals_conceded == pytest.approx(1.0)


def test_result_rates_are_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.win_rate == pytest.approx(2 / 6)
    assert result.draw_rate == pytest.approx(2 / 6)
    assert result.loss_rate == pytest.approx(2 / 6)


def test_goals_scored_variability_is_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    expected = np.std([2, 1, 3, 1, 2, 0], ddof=0)

    assert result.goals_scored_std == pytest.approx(expected)


def test_goals_conceded_variability_is_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    expected = np.std([0, 2, 0, 1, 2, 1], ddof=0)

    assert result.goals_conceded_std == pytest.approx(expected)


def test_goal_difference_variability_is_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    expected = np.std([2, -1, 3, 0, 0, -1], ddof=0)

    assert result.goal_difference_std == pytest.approx(expected)


def test_clean_sheet_metrics_are_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.clean_sheets == 2
    assert result.clean_sheet_rate == pytest.approx(2 / 6)


def test_failed_to_score_metrics_are_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.failed_to_score == 1
    assert result.failed_to_score_rate == pytest.approx(1 / 6)


def test_home_and_away_match_counts_are_correct(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.home_matches == 4
    assert result.away_matches == 2


def test_home_and_away_results_are_calculated(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.home_wins == 2
    assert result.home_draws == 1
    assert result.home_losses == 1

    assert result.away_wins == 0
    assert result.away_draws == 1
    assert result.away_losses == 1


def test_home_and_away_points_per_game_are_calculated(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.home_points_per_game == pytest.approx(7 / 4)
    assert result.away_points_per_game == pytest.approx(1 / 2)


def test_recent_matches_are_sorted_newest_first(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.matches.iloc[0]["Date"] == pd.Timestamp(
        "2026-12-01", tz="UTC"
    )


def test_max_matches_limit_is_respected(match_data):
    instance = TeamConsistencyEngine(
        max_matches=3,
        minimum_matches=2,
        recency_decay=0.90,
    )

    result = instance.analyze(match_data, "Arsenal")

    assert result.total_matches == 3


def test_team_name_matching_ignores_case_and_whitespace(engine, match_data):
    result = engine.analyze(match_data, "  arsENal  ")

    assert result.total_matches == 6


def test_team_name_matching_handles_internal_whitespace(engine, match_data):
    data = match_data.copy()
    data.loc[data["HomeTeam"] == "Arsenal", "HomeTeam"] = "Arse nal"

    result = engine.analyze(data, "Arsenal")

    assert result.total_matches == 6


def test_unrelated_team_raises_error(engine, match_data):
    with pytest.raises(TeamConsistencyError):
        engine.analyze(match_data, "Barcelona")


def test_insufficient_matches_are_reported(engine, match_data):
    instance = TeamConsistencyEngine(
        max_matches=10,
        minimum_matches=7,
        recency_decay=0.90,
    )

    result = instance.analyze(match_data, "Arsenal")

    assert result.total_matches == 6
    assert result.sufficient_data is False


def test_sufficient_matches_are_reported(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.sufficient_data is True


def test_missing_required_columns_raise_error(engine, match_data):
    invalid_data = match_data.drop(columns=["FTHG"])

    with pytest.raises(TeamConsistencyError):
        engine.analyze(invalid_data, "Arsenal")


def test_invalid_scores_raise_error(engine, match_data):
    invalid_data = match_data.copy()
    invalid_data.loc[0, "FTHG"] = -1

    with pytest.raises(TeamConsistencyError):
        engine.analyze(invalid_data, "Arsenal")


def test_non_numeric_scores_raise_error(engine, match_data):
    invalid_data = match_data.copy()
    invalid_data["FTHG"] = invalid_data["FTHG"].astype(object)
    invalid_data.loc[0, "FTHG"] = "invalid"

    with pytest.raises(TeamConsistencyError):
        engine.analyze(invalid_data, "Arsenal")


def test_invalid_dates_raise_error(engine, match_data):
    invalid_data = match_data.copy()
    invalid_data.loc[0, "Date"] = "not-a-date"

    with pytest.raises(TeamConsistencyError):
        engine.analyze(invalid_data, "Arsenal")


def test_duplicate_fixtures_are_removed(engine, match_data):
    duplicated = pd.concat(
        [match_data, match_data.iloc[[0]]],
        ignore_index=True,
    )

    result = engine.analyze(duplicated, "Arsenal")

    assert result.total_matches == 6


def test_data_quality_is_a_dictionary(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert isinstance(result.data_quality, dict)
    assert result.data_quality


def test_summary_returns_dictionary(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    summary = result.summary()

    assert isinstance(summary, dict)


def test_summary_contains_consistency_metrics(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    summary = result.summary()

    expected_keys = {
        "team",
        "total_matches",
        "wins",
        "draws",
        "losses",
        "points_per_game",
        "win_rate",
        "goals_scored_std",
        "goals_conceded_std",
        "goal_difference_std",
        "sufficient_data",
        "data_quality",
    }

    assert expected_keys.issubset(summary.keys())


def test_consistency_scores_are_finite(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert np.isfinite(result.goals_scored_std)
    assert np.isfinite(result.goals_conceded_std)
    assert np.isfinite(result.goal_difference_std)
    assert np.isfinite(result.points_per_game)


def test_consistency_metrics_are_non_negative(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert result.goals_scored_std >= 0
    assert result.goals_conceded_std >= 0
    assert result.goal_difference_std >= 0


def test_recency_weighted_metrics_are_available(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert np.isfinite(result.recency_weighted_points_per_game)
    assert np.isfinite(result.recency_weighted_goals_scored)
    assert np.isfinite(result.recency_weighted_goals_conceded)


def test_coefficient_of_variation_metrics_are_available(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert np.isfinite(result.goals_scored_cv)
    assert np.isfinite(result.goals_conceded_cv)


def test_consistency_score_is_bounded(engine, match_data):
    result = engine.analyze(match_data, "Arsenal")

    assert 0 <= result.consistency_score <= 1


def test_empty_dataframe_raises_error(engine):
    with pytest.raises(TeamConsistencyError):
        engine.analyze(pd.DataFrame(), "Arsenal")


def test_empty_team_name_raises_error(engine, match_data):
    with pytest.raises(TeamConsistencyError):
        engine.analyze(match_data, "")


def test_non_dataframe_input_raises_error(engine):
    with pytest.raises(TeamConsistencyError):
        engine.analyze([], "Arsenal")
