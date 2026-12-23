
import numpy as np
import pandas as pd
import pytest

from python.fixture_analysis.statistical_comparison_engine import (
    StatisticalComparisonEngine,
    StatisticalComparisonError,
    StatisticalComparisonResult,
)


@pytest.fixture
def engine():
    return StatisticalComparisonEngine()


@pytest.fixture
def home_metrics():
    return {
        "win_rate": 0.70,
        "avg_goals_scored": 2.1,
        "avg_goals_conceded": 0.9,
        "clean_sheet_rate": 0.40,
        "failed_to_score_rate": 0.10,
        "scoring_consistency": 0.85,
        "consistency_score": 0.80,
        "defensive_vulnerability_score": 0.25,
        "attack_strength_score": 0.80,
        "fixture_congestion_score": 0.20,
        "availability_score": 0.90,
    }


@pytest.fixture
def away_metrics():
    return {
        "win_rate": 0.40,
        "avg_goals_scored": 1.2,
        "avg_goals_conceded": 1.6,
        "clean_sheet_rate": 0.20,
        "failed_to_score_rate": 0.30,
        "scoring_consistency": 0.60,
        "consistency_score": 0.55,
        "defensive_vulnerability_score": 0.65,
        "attack_strength_score": 0.45,
        "fixture_congestion_score": 0.70,
        "availability_score": 0.65,
    }


@pytest.fixture
def comparison(engine, home_metrics, away_metrics):
    return engine.compare(
        home_team="Arsenal",
        away_team="Chelsea",
        home_metrics=home_metrics,
        away_metrics=away_metrics,
    )


def test_engine_initializes_with_defaults(engine):
    assert isinstance(engine, StatisticalComparisonEngine)


def test_engine_accepts_custom_configuration():
    engine = StatisticalComparisonEngine(
        minimum_metrics=3,
        neutral_threshold=0.05,
    )

    assert engine.minimum_metrics == 3
    assert engine.neutral_threshold == pytest.approx(0.05)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum_metrics": 0},
        {"minimum_metrics": -1},
        {"minimum_metrics": 1.5},
        {"neutral_threshold": -0.1},
        {"neutral_threshold": 1.1},
        {"neutral_threshold": "invalid"},
    ],
)
def test_invalid_constructor_arguments_raise_error(kwargs):
    with pytest.raises(StatisticalComparisonError):
        StatisticalComparisonEngine(**kwargs)


def test_compare_returns_result_object(comparison):
    assert isinstance(comparison, StatisticalComparisonResult)


def test_correct_teams_are_identified(comparison):
    assert comparison.home_team == "Arsenal"
    assert comparison.away_team == "Chelsea"


def test_comparison_contains_dataframe(comparison):
    assert isinstance(comparison.comparisons, pd.DataFrame)


def test_all_shared_numeric_metrics_are_compared(comparison):
    assert len(comparison.comparisons) == 11


def test_home_team_has_higher_win_rate(comparison):
    row = comparison.comparisons.set_index("metric").loc["win_rate"]

    assert row["advantage"] == "home"


def test_home_team_has_higher_attack_strength(comparison):
    row = comparison.comparisons.set_index("metric").loc[
        "attack_strength_score"
    ]

    assert row["advantage"] == "home"


def test_lower_goals_conceded_is_better(comparison):
    row = comparison.comparisons.set_index("metric").loc[
        "avg_goals_conceded"
    ]

    assert row["advantage"] == "home"


def test_lower_defensive_vulnerability_is_better(comparison):
    row = comparison.comparisons.set_index("metric").loc[
        "defensive_vulnerability_score"
    ]

    assert row["advantage"] == "home"


def test_lower_fixture_congestion_is_better(comparison):
    row = comparison.comparisons.set_index("metric").loc[
        "fixture_congestion_score"
    ]

    assert row["advantage"] == "home"


def test_lower_failed_to_score_rate_is_better(comparison):
    row = comparison.comparisons.set_index("metric").loc[
        "failed_to_score_rate"
    ]

    assert row["advantage"] == "home"


def test_comparison_difference_is_numeric(comparison):
    assert pd.api.types.is_numeric_dtype(
        comparison.comparisons["difference"]
    )


def test_normalized_difference_is_bounded(comparison):
    values = comparison.comparisons["normalized_difference"]

    assert values.between(-1, 1).all()


def test_comparison_scores_are_bounded(comparison):
    assert -1 <= comparison.home_advantage_score <= 1
    assert -1 <= comparison.away_advantage_score <= 1


def test_home_advantage_score_is_higher(comparison):
    assert (
        comparison.home_advantage_score
        > comparison.away_advantage_score
    )


def test_winner_is_home(comparison):
    assert comparison.overall_advantage == "home"


def test_missing_metrics_are_not_treated_as_zero(engine):
    result = engine.compare(
        "Arsenal",
        "Chelsea",
        {"win_rate": 0.7, "avg_goals_scored": np.nan},
        {"win_rate": 0.4, "avg_goals_scored": 1.2},
    )

    assert len(result.comparisons) == 1


def test_unmatched_metrics_are_excluded(engine):
    result = engine.compare(
        "Arsenal",
        "Chelsea",
        {"win_rate": 0.7, "home_only_metric": 5},
        {"win_rate": 0.4, "away_only_metric": 8},
    )

    assert len(result.comparisons) == 1


def test_no_shared_numeric_metrics_raise_error(engine):
    with pytest.raises(StatisticalComparisonError):
        engine.compare(
            "Arsenal",
            "Chelsea",
            {"team_name": "Arsenal"},
            {"team_name": "Chelsea"},
        )


def test_insufficient_metrics_are_reported(engine):
    result = engine.compare(
        "Arsenal",
        "Chelsea",
        {"win_rate": 0.7},
        {"win_rate": 0.4},
    )

    assert result.sufficient_data is False


def test_sufficient_metrics_are_reported(comparison):
    assert comparison.sufficient_data is True


def test_equal_metrics_produce_no_advantage(engine):
    result = engine.compare(
        "Arsenal",
        "Chelsea",
        {"win_rate": 0.5, "avg_goals_scored": 1.5},
        {"win_rate": 0.5, "avg_goals_scored": 1.5},
    )

    assert result.overall_advantage == "neutral"


def test_neutral_threshold_is_respected():
    engine = StatisticalComparisonEngine(
        minimum_metrics=1,
        neutral_threshold=0.10,
    )

    result = engine.compare(
        "Arsenal",
        "Chelsea",
        {"win_rate": 0.51},
        {"win_rate": 0.50},
    )

    assert result.overall_advantage == "neutral"


def test_team_names_are_validated(engine):
    with pytest.raises(StatisticalComparisonError):
        engine.compare(
            "",
            "Chelsea",
            {"win_rate": 0.7},
            {"win_rate": 0.4},
        )


def test_metrics_must_be_dictionaries(engine):
    with pytest.raises(StatisticalComparisonError):
        engine.compare(
            "Arsenal",
            "Chelsea",
            [0.7],
            {"win_rate": 0.4},
        )


def test_infinite_metric_values_are_excluded(engine):
    result = engine.compare(
        "Arsenal",
        "Chelsea",
        {"win_rate": np.inf, "avg_goals_scored": 2.0},
        {"win_rate": 0.4, "avg_goals_scored": 1.0},
    )

    assert len(result.comparisons) == 1


def test_negative_metric_values_are_handled(engine):
    result = engine.compare(
        "Arsenal",
        "Chelsea",
        {"goal_difference": -2},
        {"goal_difference": -5},
    )

    assert len(result.comparisons) == 1


def test_summary_returns_dictionary(comparison):
    assert isinstance(comparison.summary(), dict)


def test_summary_contains_expected_keys(comparison):
    summary = comparison.summary()

    expected_keys = {
        "home_team",
        "away_team",
        "metrics_compared",
        "home_advantage_score",
        "away_advantage_score",
        "overall_advantage",
        "sufficient_data",
        "data_quality",
    }

    assert expected_keys.issubset(summary.keys())


def test_data_quality_is_dictionary(comparison):
    assert isinstance(comparison.data_quality, dict)


def test_invalid_metric_names_are_handled(engine):
    result = engine.compare(
        "Arsenal",
        "Chelsea",
        {"": 0.7, "win_rate": 0.6},
        {"": 0.4, "win_rate": 0.5},
    )

    assert len(result.comparisons) == 1


def test_metric_comparison_is_deterministic(
    engine,
    home_metrics,
    away_metrics,
):
    first = engine.compare(
        "Arsenal", "Chelsea", home_metrics, away_metrics
    )
    second = engine.compare(
        "Arsenal", "Chelsea", home_metrics, away_metrics
    )

    pd.testing.assert_frame_equal(
        first.comparisons,
        second.comparisons,
    )
