
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from python.fixture_analysis.attacking_strength_engine import (
    AttackingStrengthEngine,
    AttackingStrengthError,
    AttackingStrengthResult,
)


@pytest.fixture
def sample_matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Date": "2026-12-20",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 0,
            },
            {
                "Date": "2026-12-17",
                "HomeTeam": "Liverpool",
                "AwayTeam": "Arsenal",
                "FTHG": 2,
                "FTAG": 1,
            },
            {
                "Date": "2026-12-14",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Everton",
                "FTHG": 3,
                "FTAG": 0,
            },
            {
                "Date": "2026-12-10",
                "HomeTeam": "Newcastle",
                "AwayTeam": "Arsenal",
                "FTHG": 1,
                "FTAG": 1,
            },
            {
                "Date": "2026-12-06",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Tottenham",
                "FTHG": 2,
                "FTAG": 2,
            },
            {
                "Date": "2026-12-02",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Man City",
                "FTHG": 0,
                "FTAG": 1,
            },
            {
                "Date": "2026-12-01",
                "HomeTeam": "Chelsea",
                "AwayTeam": "Liverpool",
                "FTHG": 1,
                "FTAG": 2,
            },
        ]
    )


def test_engine_initializes_with_default_values():
    engine = AttackingStrengthEngine()

    assert engine.max_matches == 10
    assert engine.minimum_matches == 3


def test_engine_initializes_with_custom_values():
    engine = AttackingStrengthEngine(
        max_matches=15,
        minimum_matches=5,
        recency_decay=0.85,
    )

    assert engine.max_matches == 15
    assert engine.minimum_matches == 5
    assert engine.recency_decay == 0.85


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_matches": 0},
        {"max_matches": -1},
        {"minimum_matches": 0},
        {"minimum_matches": -1},
        {"max_matches": 3, "minimum_matches": 4},
        {"recency_decay": 0},
        {"recency_decay": 1.1},
        {"recency_decay": -0.1},
    ],
)
def test_invalid_constructor_arguments_raise_error(kwargs):
    with pytest.raises(AttackingStrengthError):
        AttackingStrengthEngine(**kwargs)


def test_analyze_returns_correct_result_type(sample_matches):
    engine = AttackingStrengthEngine()
    result = engine.analyze(sample_matches, "Arsenal")

    assert isinstance(result, AttackingStrengthResult)


def test_analyze_returns_six_arsenal_matches(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.matches_analyzed == 6


def test_analyze_excludes_unrelated_team_matches(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert len(result.matches) == 6
    assert all(
        (result.matches["HomeTeam"] == "Arsenal")
        | (result.matches["AwayTeam"] == "Arsenal")
    )


def test_total_goals_scored_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.total_goals_scored == 9


def test_average_goals_scored_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.avg_goals_scored == pytest.approx(1.5)


def test_goals_scored_standard_deviation_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.goals_scored_std == pytest.approx(
        np.std([2, 1, 3, 1, 2, 0])
    )


def test_scored_at_least_one_rate_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.scored_1plus_rate == pytest.approx(5 / 6)


def test_scored_at_least_two_rate_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.scored_2plus_rate == pytest.approx(3 / 6)


def test_scored_at_least_three_rate_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.scored_3plus_rate == pytest.approx(1 / 6)


def test_failed_to_score_count_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.failed_to_score == 1


def test_failed_to_score_rate_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.failed_to_score_rate == pytest.approx(1 / 6)


def test_home_matches_count_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.home_matches == 4


def test_away_matches_count_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.away_matches == 2


def test_home_goals_scored_are_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.home_goals_scored == 7
    assert result.home_avg_goals_scored == pytest.approx(1.75)


def test_away_goals_scored_are_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.away_goals_scored == 2
    assert result.away_avg_goals_scored == pytest.approx(1.0)


def test_multi_goal_matches_count_is_correct(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.multi_goal_matches == 3


def test_scoring_consistency_is_bounded(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert 0 <= result.scoring_consistency <= 1


def test_attack_strength_score_is_bounded(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert 0 <= result.attack_strength_score <= 1


def test_recency_weighted_average_is_available(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.recency_weighted_avg_goals is not None
    assert result.recency_weighted_avg_goals >= 0


def test_newest_match_is_first(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    dates = pd.to_datetime(result.matches["Date"], utc=True)

    assert dates.is_monotonic_decreasing


def test_max_matches_is_respected(sample_matches):
    engine = AttackingStrengthEngine(max_matches=3, minimum_matches=2)
    result = engine.analyze(sample_matches, "Arsenal")

    assert result.matches_analyzed == 3


def test_team_name_matching_ignores_case_and_whitespace(sample_matches):
    result = AttackingStrengthEngine().analyze(
        sample_matches,
        "  aRsEnAl  ",
    )

    assert result.matches_analyzed == 6


def test_team_name_matching_handles_internal_whitespace(sample_matches):
    data = sample_matches.copy()
    data.loc[0, "HomeTeam"] = "Arsena   l"

    result = AttackingStrengthEngine().analyze(data, "Arsenal")

    assert result.matches_analyzed == 6


def test_missing_team_raises_error(sample_matches):
    with pytest.raises(AttackingStrengthError):
        AttackingStrengthEngine().analyze(sample_matches, "Manchester United")


def test_empty_dataframe_raises_error():
    with pytest.raises(AttackingStrengthError):
        AttackingStrengthEngine().analyze(pd.DataFrame(), "Arsenal")


def test_missing_required_columns_raise_error(sample_matches):
    data = sample_matches.drop(columns=["FTHG"])

    with pytest.raises(AttackingStrengthError):
        AttackingStrengthEngine().analyze(data, "Arsenal")


def test_negative_scores_raise_error(sample_matches):
    data = sample_matches.copy()
    data["FTHG"] = data["FTHG"].astype(object)
    data.loc[0, "FTHG"] = -1

    with pytest.raises(AttackingStrengthError):
        AttackingStrengthEngine().analyze(data, "Arsenal")


def test_non_numeric_scores_raise_error(sample_matches):
    data = sample_matches.copy()
    data["FTHG"] = data["FTHG"].astype(object)
    data.loc[0, "FTHG"] = "invalid"

    with pytest.raises(AttackingStrengthError):
        AttackingStrengthEngine().analyze(data, "Arsenal")


def test_invalid_dates_raise_error(sample_matches):
    data = sample_matches.copy()
    data["Date"] = data["Date"].astype(object)
    data.loc[0, "Date"] = "not-a-date"

    with pytest.raises(AttackingStrengthError):
        AttackingStrengthEngine().analyze(data, "Arsenal")


def test_duplicate_fixtures_are_removed(sample_matches):
    data = pd.concat(
        [sample_matches, sample_matches.iloc[[0]]],
        ignore_index=True,
    )

    result = AttackingStrengthEngine().analyze(data, "Arsenal")

    assert result.matches_analyzed == 6


def test_insufficient_matches_are_identified(sample_matches):
    engine = AttackingStrengthEngine(
        max_matches=10,
        minimum_matches=7,
    )

    result = engine.analyze(sample_matches, "Arsenal")

    assert result.sufficient_data is False


def test_sufficient_matches_are_identified(sample_matches):
    engine = AttackingStrengthEngine(
        max_matches=10,
        minimum_matches=5,
    )

    result = engine.analyze(sample_matches, "Arsenal")

    assert result.sufficient_data is True


def test_data_quality_is_a_dictionary(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert isinstance(result.data_quality, dict)


def test_summary_returns_dictionary(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert isinstance(result.summary(), dict)


def test_summary_contains_key_attacking_metrics(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")
    summary = result.summary()

    expected_keys = {
        "team",
        "matches_analyzed",
        "total_goals_scored",
        "avg_goals_scored",
        "scored_1plus_rate",
        "scored_2plus_rate",
        "scored_3plus_rate",
        "failed_to_score_rate",
        "home_avg_goals_scored",
        "away_avg_goals_scored",
        "attack_strength_score",
        "scoring_consistency",
        "sufficient_data",
        "data_quality",
    }

    assert expected_keys.issubset(summary.keys())


def test_result_contains_team_name(sample_matches):
    result = AttackingStrengthEngine().analyze(sample_matches, "Arsenal")

    assert result.team == "Arsenal"


def test_zero_goal_team_has_zero_attack_metrics():
    data = pd.DataFrame(
        [
            {
                "Date": "2026-12-20",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 0,
                "FTAG": 1,
            },
            {
                "Date": "2026-12-17",
                "HomeTeam": "Liverpool",
                "AwayTeam": "Arsenal",
                "FTHG": 2,
                "FTAG": 0,
            },
            {
                "Date": "2026-12-14",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Everton",
                "FTHG": 0,
                "FTAG": 0,
            },
        ]
    )

    result = AttackingStrengthEngine().analyze(data, "Arsenal")

    assert result.total_goals_scored == 0
    assert result.avg_goals_scored == 0
    assert result.scored_1plus_rate == 0
    assert result.failed_to_score == 3
    assert result.attack_strength_score == 0
