
from __future__ import annotations

import pandas as pd
import pytest

from python.fixture_analysis.fixture_congestion_engine import (
    FixtureCongestionEngine,
    FixtureCongestionError,
    FixtureCongestionResult,
)


@pytest.fixture
def sample_matches():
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


@pytest.fixture
def engine():
    return FixtureCongestionEngine()


def test_engine_initializes_with_default_values():
    instance = FixtureCongestionEngine()

    assert instance.short_rest_days == 3
    assert instance.congestion_window_days == 7


def test_engine_accepts_custom_values():
    instance = FixtureCongestionEngine(
        short_rest_days=4,
        congestion_window_days=10,
    )

    assert instance.short_rest_days == 4
    assert instance.congestion_window_days == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"short_rest_days": 0},
        {"short_rest_days": -1},
        {"congestion_window_days": 0},
        {"congestion_window_days": -1},
        {"short_rest_days": 8, "congestion_window_days": 7},
    ],
)
def test_invalid_constructor_values_raise_error(kwargs):
    with pytest.raises(FixtureCongestionError):
        FixtureCongestionEngine(**kwargs)


def test_analyze_returns_result_object(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert isinstance(result, FixtureCongestionResult)


def test_correct_team_match_count(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.matches_analyzed == 6


def test_unrelated_matches_are_excluded(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert len(result.matches) == 6


def test_days_since_last_match(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.days_since_last_match == 3


def test_matches_in_last_seven_days(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.matches_last_7_days == 2


def test_matches_in_last_fourteen_days(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.matches_last_14_days == 4


def test_matches_in_last_thirty_days(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.matches_last_30_days == 6


def test_average_rest_days_are_correct(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.avg_rest_days == pytest.approx(3.6)


def test_minimum_rest_days_are_correct(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.minimum_rest_days == 3


def test_short_rest_count_is_correct(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.short_rest_count == 2


def test_short_rest_rate_is_correct(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.short_rest_rate == pytest.approx(2 / 5)


def test_congestion_is_detected(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.is_congested is True


def test_congestion_score_is_bounded(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert 0 <= result.congestion_score <= 1


def test_recovery_status_is_returned(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert isinstance(result.recovery_status, str)
    assert result.recovery_status


def test_matches_are_sorted_newest_first(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    dates = pd.to_datetime(result.matches["Date"], utc=True)

    assert dates.is_monotonic_decreasing


def test_team_matching_ignores_case_and_whitespace(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "  aRsEnAl  ",
        "2026-12-23",
    )

    assert result.matches_analyzed == 6


def test_team_matching_handles_internal_whitespace(engine, sample_matches):
    data = sample_matches.copy()
    data.loc[0, "HomeTeam"] = "Arsena   l"

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23",
    )

    assert result.matches_analyzed == 6


def test_missing_team_raises_error(engine, sample_matches):
    with pytest.raises(FixtureCongestionError):
        engine.analyze(
            sample_matches,
            "Manchester United",
            "2026-12-23",
        )


def test_empty_dataframe_raises_error(engine):
    with pytest.raises(FixtureCongestionError):
        engine.analyze(
            pd.DataFrame(),
            "Arsenal",
            "2026-12-23",
        )


def test_missing_columns_raise_error(engine, sample_matches):
    data = sample_matches.drop(columns=["Date"])

    with pytest.raises(FixtureCongestionError):
        engine.analyze(data, "Arsenal", "2026-12-23")


def test_invalid_fixture_date_raises_error(engine, sample_matches):
    with pytest.raises(FixtureCongestionError):
        engine.analyze(
            sample_matches,
            "Arsenal",
            "not-a-date",
        )


def test_invalid_match_date_raises_error(engine, sample_matches):
    data = sample_matches.copy()
    data["Date"] = data["Date"].astype(object)
    data.loc[0, "Date"] = "invalid-date"

    with pytest.raises(FixtureCongestionError):
        engine.analyze(data, "Arsenal", "2026-12-23")


def test_future_match_is_rejected(engine, sample_matches):
    data = sample_matches.copy()
    data.loc[0, "Date"] = "2026-12-25"

    with pytest.raises(FixtureCongestionError):
        engine.analyze(data, "Arsenal", "2026-12-23")


def test_duplicate_fixtures_are_removed(engine, sample_matches):
    data = pd.concat(
        [sample_matches, sample_matches.iloc[[0]]],
        ignore_index=True,
    )

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23",
    )

    assert result.matches_analyzed == 6


def test_single_match_has_no_rest_interval(engine):
    data = pd.DataFrame(
        [
            {
                "Date": "2026-12-20",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 0,
            }
        ]
    )

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23",
    )

    assert result.matches_analyzed == 1
    assert result.avg_rest_days == 0
    assert result.minimum_rest_days == 0
    assert result.short_rest_count == 0


def test_no_congestion_for_well_rested_team(engine):
    data = pd.DataFrame(
        [
            {
                "Date": "2026-12-20",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Chelsea",
                "FTHG": 2,
                "FTAG": 0,
            },
            {
                "Date": "2026-12-10",
                "HomeTeam": "Liverpool",
                "AwayTeam": "Arsenal",
                "FTHG": 2,
                "FTAG": 1,
            },
            {
                "Date": "2026-11-30",
                "HomeTeam": "Arsenal",
                "AwayTeam": "Everton",
                "FTHG": 3,
                "FTAG": 0,
            },
        ]
    )

    result = engine.analyze(
        data,
        "Arsenal",
        "2026-12-23",
    )

    assert result.is_congested is False
    assert result.short_rest_count == 0


def test_data_quality_is_dictionary(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert isinstance(result.data_quality, dict)


def test_summary_returns_dictionary(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert isinstance(result.summary(), dict)


def test_summary_contains_expected_keys(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    summary = result.summary()

    expected = {
        "team",
        "fixture_date",
        "matches_analyzed",
        "days_since_last_match",
        "matches_last_7_days",
        "matches_last_14_days",
        "matches_last_30_days",
        "avg_rest_days",
        "minimum_rest_days",
        "short_rest_count",
        "short_rest_rate",
        "is_congested",
        "congestion_score",
        "recovery_status",
        "sufficient_data",
        "data_quality",
    }

    assert expected.issubset(summary.keys())


def test_fixture_date_is_preserved(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert "2026-12-23" in str(result.fixture_date)


def test_sufficient_data_is_identified(engine, sample_matches):
    result = engine.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.sufficient_data is True


def test_minimum_matches_can_be_configured(sample_matches):
    instance = FixtureCongestionEngine(minimum_matches=8)

    result = instance.analyze(
        sample_matches,
        "Arsenal",
        "2026-12-23",
    )

    assert result.sufficient_data is False
