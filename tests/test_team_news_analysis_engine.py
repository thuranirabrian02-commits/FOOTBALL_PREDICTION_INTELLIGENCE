
from __future__ import annotations

import pandas as pd
import pytest

from python.fixture_analysis.team_news_analysis_engine import (
    TeamNewsAnalysisEngine,
    TeamNewsAnalysisError,
    TeamNewsAnalysisResult,
)


@pytest.fixture
def sample_news():
    return pd.DataFrame(
        [
            {
                "Team": "Arsenal",
                "Player": "Player A",
                "Status": "injured",
                "Importance": 5,
                "Source": "Official Club",
                "Verified": True,
                "UpdatedAt": "2026-12-22 10:00:00",
            },
            {
                "Team": "Arsenal",
                "Player": "Player B",
                "Status": "suspended",
                "Importance": 4,
                "Source": "League",
                "Verified": True,
                "UpdatedAt": "2026-12-22 11:00:00",
            },
            {
                "Team": "Arsenal",
                "Player": "Player C",
                "Status": "doubtful",
                "Importance": 3,
                "Source": "Reliable News",
                "Verified": True,
                "UpdatedAt": "2026-12-22 12:00:00",
            },
            {
                "Team": "Arsenal",
                "Player": "Player D",
                "Status": "available",
                "Importance": 2,
                "Source": "Official Club",
                "Verified": True,
                "UpdatedAt": "2026-12-22 13:00:00",
            },
            {
                "Team": "Chelsea",
                "Player": "Player E",
                "Status": "injured",
                "Importance": 5,
                "Source": "Official Club",
                "Verified": True,
                "UpdatedAt": "2026-12-22 10:00:00",
            },
        ]
    )


@pytest.fixture
def engine():
    return TeamNewsAnalysisEngine()


def test_engine_initializes_with_defaults():
    instance = TeamNewsAnalysisEngine()

    assert instance.freshness_hours == 48
    assert instance.minimum_verified_importance == 4


def test_engine_accepts_custom_configuration():
    instance = TeamNewsAnalysisEngine(
        freshness_hours=24,
        minimum_verified_importance=3,
    )

    assert instance.freshness_hours == 24
    assert instance.minimum_verified_importance == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"freshness_hours": 0},
        {"freshness_hours": -1},
        {"minimum_verified_importance": 0},
        {"minimum_verified_importance": 6},
        {"freshness_hours": 2.5},
        {"minimum_verified_importance": 2.5},
    ],
)
def test_invalid_constructor_arguments_raise_error(kwargs):
    with pytest.raises(TeamNewsAnalysisError):
        TeamNewsAnalysisEngine(**kwargs)


def test_analyze_returns_result_object(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert isinstance(result, TeamNewsAnalysisResult)


def test_correct_team_is_identified(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.team == "Arsenal"


def test_only_selected_team_reports_are_used(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.players_reported == 4
    assert all(result.reports["Team"] == "Arsenal")


def test_verified_report_count_is_correct(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.verified_reports == 4


def test_injured_count_is_correct(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.injured_count == 1


def test_suspended_count_is_correct(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.suspended_count == 1


def test_doubtful_count_is_correct(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.doubtful_count == 1


def test_available_count_is_correct(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.available_count == 1


def test_key_players_unavailable_count_is_correct(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.key_players_unavailable == 2


def test_total_absence_importance_is_correct(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.total_absence_importance == pytest.approx(10.5)


def test_availability_score_is_bounded(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert 0 <= result.availability_score <= 1


def test_availability_score_reflects_absences(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.availability_score < 1


def test_unverified_reports_do_not_affect_absence_impact(
    engine,
    sample_news,
):
    data = sample_news.copy()
    data.loc[0, "Verified"] = False

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.verified_reports == 3
    assert result.total_absence_importance == pytest.approx(5.5)


def test_unverified_reports_are_counted_separately(
    engine,
    sample_news,
):
    data = sample_news.copy()
    data.loc[0, "Verified"] = False

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.unverified_reports == 1


def test_stale_reports_are_excluded(engine, sample_news):
    data = sample_news.copy()
    data.loc[0, "UpdatedAt"] = "2026-12-19 00:00:00"

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.stale_reports == 1
    assert result.total_absence_importance == pytest.approx(5.5)


def test_future_report_updates_raise_error(engine, sample_news):
    data = sample_news.copy()
    data.loc[0, "UpdatedAt"] = "2026-12-24 12:00:00"

    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            data,
            "Arsenal",
            "2026-12-23 12:00:00",
        )


def test_team_matching_ignores_case_and_whitespace(
    engine,
    sample_news,
):
    result = engine.analyze(
        sample_news,
        "  aRsEnAl  ",
        "2026-12-23 12:00:00",
    )

    assert result.players_reported == 4


def test_internal_whitespace_is_normalized(engine, sample_news):
    data = sample_news.copy()
    data.loc[0, "Team"] = "Arsena   l"

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.players_reported == 4


def test_missing_team_raises_error(engine, sample_news):
    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            sample_news,
            "Manchester United",
            "2026-12-23 12:00:00",
        )


def test_empty_dataframe_raises_error(engine):
    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            pd.DataFrame(),
            "Arsenal",
            "2026-12-23 12:00:00",
        )


def test_missing_required_columns_raise_error(engine, sample_news):
    data = sample_news.drop(columns=["Verified"])

    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            data,
            "Arsenal",
            "2026-12-23 12:00:00",
        )


def test_invalid_fixture_date_raises_error(engine, sample_news):
    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            sample_news,
            "Arsenal",
            "invalid-date",
        )


def test_invalid_update_date_raises_error(engine, sample_news):
    data = sample_news.copy()
    data["UpdatedAt"] = data["UpdatedAt"].astype(object)
    data.loc[0, "UpdatedAt"] = "invalid-date"

    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            data,
            "Arsenal",
            "2026-12-23 12:00:00",
        )


def test_invalid_importance_raises_error(engine, sample_news):
    data = sample_news.copy()
    data["Importance"] = data["Importance"].astype(object)
    data.loc[0, "Importance"] = 8

    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            data,
            "Arsenal",
            "2026-12-23 12:00:00",
        )


def test_non_numeric_importance_raises_error(engine, sample_news):
    data = sample_news.copy()
    data["Importance"] = data["Importance"].astype(object)
    data.loc[0, "Importance"] = "high"

    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            data,
            "Arsenal",
            "2026-12-23 12:00:00",
        )


def test_invalid_status_raises_error(engine, sample_news):
    data = sample_news.copy()
    data.loc[0, "Status"] = "maybe"

    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            data,
            "Arsenal",
            "2026-12-23 12:00:00",
        )


def test_invalid_verified_value_raises_error(engine, sample_news):
    data = sample_news.copy()
    data["Verified"] = data["Verified"].astype(object)
    data.loc[0, "Verified"] = "yes"

    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            data,
            "Arsenal",
            "2026-12-23 12:00:00",
        )


def test_duplicate_player_reports_are_removed(engine, sample_news):
    data = pd.concat(
        [sample_news, sample_news.iloc[[0]]],
        ignore_index=True,
    )

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.players_reported == 4


def test_unknown_status_is_counted_as_unknown(engine, sample_news):
    data = sample_news.copy()
    data.loc[0, "Status"] = "unknown"

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.unknown_count == 1


def test_unknown_status_does_not_reduce_availability_score(
    engine,
    sample_news,
):
    data = sample_news.copy()
    data.loc[0, "Status"] = "unknown"

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.total_absence_importance == pytest.approx(5.5)


def test_minimum_verified_importance_is_configurable(sample_news):
    instance = TeamNewsAnalysisEngine(
        minimum_verified_importance=3
    )

    result = instance.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert result.key_players_unavailable == 3


def test_data_quality_is_dictionary(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert isinstance(result.data_quality, dict)


def test_summary_returns_dictionary(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    assert isinstance(result.summary(), dict)


def test_summary_contains_expected_keys(engine, sample_news):
    result = engine.analyze(
        sample_news,
        "Arsenal",
        "2026-12-23 12:00:00",
    )

    summary = result.summary()

    expected = {
        "team",
        "fixture_date",
        "players_reported",
        "verified_reports",
        "unverified_reports",
        "stale_reports",
        "injured_count",
        "suspended_count",
        "doubtful_count",
        "available_count",
        "unknown_count",
        "key_players_unavailable",
        "total_absence_importance",
        "availability_score",
        "sufficient_data",
        "data_quality",
    }

    assert expected.issubset(summary.keys())


def test_no_reports_raise_error(engine):
    data = pd.DataFrame(
        [
            {
                "Team": "Chelsea",
                "Player": "Player X",
                "Status": "injured",
                "Importance": 4,
                "Source": "Official Club",
                "Verified": True,
                "UpdatedAt": "2026-12-22 10:00:00",
            }
        ]
    )

    with pytest.raises(TeamNewsAnalysisError):
        engine.analyze(
            data,
            "Arsenal",
            "2026-12-23 12:00:00",
        )
