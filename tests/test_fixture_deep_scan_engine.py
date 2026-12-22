
import pandas as pd
import pytest

from python.fixture_analysis.fixture_deep_scan_engine import (
    FixtureDeepScanEngine,
    FixtureDeepScanError,
    FixtureDeepScanResult,
)


@pytest.fixture
def historical_matches():
    return pd.DataFrame(
        [
            {
                "date": "2026-12-10",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_goals": 3,
                "away_goals": 1,
            },
            {
                "date": "2026-11-20",
                "home_team": "Chelsea",
                "away_team": "Arsenal",
                "home_goals": 1,
                "away_goals": 2,
            },
            {
                "date": "2026-10-15",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_goals": 0,
                "away_goals": 0,
            },
            {
                "date": "2026-09-10",
                "home_team": "Arsenal",
                "away_team": "Everton",
                "home_goals": 2,
                "away_goals": 0,
            },
            {
                "date": "2026-08-01",
                "home_team": "Liverpool",
                "away_team": "Chelsea",
                "home_goals": 2,
                "away_goals": 1,
            },
            {
                "date": "2026-07-01",
                "home_team": "Chelsea",
                "away_team": "Tottenham",
                "home_goals": 0,
                "away_goals": 1,
            },
        ]
    )


@pytest.fixture
def engine():
    return FixtureDeepScanEngine()


def test_engine_import():
    assert FixtureDeepScanEngine is not None


def test_result_class_import():
    assert FixtureDeepScanResult is not None


def test_error_class_import():
    assert FixtureDeepScanError is not None


def test_analyze_returns_result(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )
    assert isinstance(result, FixtureDeepScanResult)


def test_result_contains_correct_home_team(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )
    assert result.home_team == "Arsenal"


def test_result_contains_correct_away_team(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )
    assert result.away_team == "Chelsea"


def test_head_to_head_analysis_is_included(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )
    assert result.head_to_head is not None


def test_home_performance_analysis_is_included(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )
    assert result.home_performance is not None


def test_away_performance_analysis_is_included(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )
    assert result.away_performance is not None


def test_head_to_head_match_count(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )
    assert result.head_to_head.total_matches == 3


def test_home_performance_match_count(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )
    assert result.home_performance.total_matches == 3


def test_away_performance_match_count(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )
    assert result.away_performance.total_matches == 3


def test_home_and_away_teams_must_be_different(
    engine,
    historical_matches,
):
    with pytest.raises(FixtureDeepScanError):
        engine.analyze(
            historical_matches,
            "Arsenal",
            "Arsenal",
        )


def test_empty_team_name_is_rejected(engine, historical_matches):
    with pytest.raises(FixtureDeepScanError):
        engine.analyze(
            historical_matches,
            "",
            "Chelsea",
        )


def test_empty_away_team_name_is_rejected(engine, historical_matches):
    with pytest.raises(FixtureDeepScanError):
        engine.analyze(
            historical_matches,
            "Arsenal",
            "",
        )


def test_non_dataframe_is_rejected(engine):
    with pytest.raises(FixtureDeepScanError):
        engine.analyze([], "Arsenal", "Chelsea")


def test_missing_columns_are_rejected(engine):
    data = pd.DataFrame(
        {
            "date": ["2026-12-10"],
            "home_team": ["Arsenal"],
            "away_team": ["Chelsea"],
        }
    )

    with pytest.raises(FixtureDeepScanError):
        engine.analyze(data, "Arsenal", "Chelsea")


def test_empty_dataframe_returns_valid_result(engine):
    data = pd.DataFrame(
        columns=[
            "date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
        ]
    )

    result = engine.analyze(data, "Arsenal", "Chelsea")

    assert isinstance(result, FixtureDeepScanResult)
    assert result.head_to_head.total_matches == 0
    assert result.home_performance.total_matches == 0
    assert result.away_performance.total_matches == 0


def test_overall_sufficient_data_is_false_with_small_dataset(
    engine,
    historical_matches,
):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    assert result.sufficient_data is False


def test_data_quality_returns_dictionary(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    assert isinstance(result.data_quality, dict)


def test_data_quality_contains_component_statuses(
    engine,
    historical_matches,
):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    assert "head_to_head_sufficient" in result.data_quality
    assert "home_performance_sufficient" in result.data_quality
    assert "away_performance_sufficient" in result.data_quality


def test_warnings_are_a_list(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    assert isinstance(result.warnings, list)


def test_summary_returns_dictionary(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    assert isinstance(result.summary(), dict)


def test_summary_contains_fixture_teams(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    summary = result.summary()

    assert summary["home_team"] == "Arsenal"
    assert summary["away_team"] == "Chelsea"


def test_summary_contains_all_three_analysis_sections(
    engine,
    historical_matches,
):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    summary = result.summary()

    assert "head_to_head" in summary
    assert "home_performance" in summary
    assert "away_performance" in summary


def test_team_matching_is_case_insensitive(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "arsenal",
        "chelsea",
    )

    assert result.head_to_head.total_matches == 3
    assert result.home_performance.total_matches == 3
    assert result.away_performance.total_matches == 3


def test_invalid_minimum_h2h_matches():
    with pytest.raises(FixtureDeepScanError):
        FixtureDeepScanEngine(minimum_h2h_matches=0)


def test_invalid_minimum_home_matches():
    with pytest.raises(FixtureDeepScanError):
        FixtureDeepScanEngine(minimum_home_matches=0)


def test_invalid_minimum_away_matches():
    with pytest.raises(FixtureDeepScanError):
        FixtureDeepScanEngine(minimum_away_matches=0)


def test_invalid_max_h2h_matches():
    with pytest.raises(FixtureDeepScanError):
        FixtureDeepScanEngine(max_h2h_matches=0)


def test_invalid_max_team_matches():
    with pytest.raises(FixtureDeepScanError):
        FixtureDeepScanEngine(max_team_matches=0)


def test_invalid_recency_decay():
    with pytest.raises(FixtureDeepScanError):
        FixtureDeepScanEngine(recency_decay=1.5)


def test_custom_minimum_thresholds_are_supported(historical_matches):
    engine = FixtureDeepScanEngine(
        minimum_h2h_matches=2,
        minimum_home_matches=3,
        minimum_away_matches=3,
    )

    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    assert result.sufficient_data is True


def test_result_preserves_component_summary_data(
    engine,
    historical_matches,
):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    assert isinstance(result.head_to_head.summary(), dict)
    assert isinstance(result.home_performance.summary(), dict)
    assert isinstance(result.away_performance.summary(), dict)
