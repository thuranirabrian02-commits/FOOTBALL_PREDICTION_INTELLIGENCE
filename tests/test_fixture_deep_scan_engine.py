
import pandas as pd
import pytest
from types import SimpleNamespace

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


# ---------------------------------------------------------
# IMPORT AND BASIC ENGINE TESTS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# MANDATORY ANALYSIS TESTS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# INPUT VALIDATION TESTS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# DATA QUALITY AND SUFFICIENCY TESTS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# SUMMARY TESTS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# TEAM MATCHING TESTS
# ---------------------------------------------------------

def test_team_matching_is_case_insensitive(engine, historical_matches):
    result = engine.analyze(
        historical_matches,
        "arsenal",
        "chelsea",
    )

    assert result.head_to_head.total_matches == 3
    assert result.home_performance.total_matches == 3
    assert result.away_performance.total_matches == 3


# ---------------------------------------------------------
# CONFIGURATION VALIDATION TESTS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# COMPONENT SUMMARY PRESERVATION
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# POINT-IN-TIME VALIDATION TESTS
# ---------------------------------------------------------

def test_fixture_date_excludes_future_matches(
    engine,
    historical_matches,
):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-01",
    )

    assert result.point_in_time_validated is True
    assert result.data_quality["historical_rows_received"] == 6
    assert result.data_quality["historical_rows_used"] == 5
    assert (
        result.data_quality[
            "future_or_fixture_date_rows_excluded"
        ]
        == 1
    )


def test_fixture_date_excludes_matches_on_fixture_day(
    engine,
    historical_matches,
):
    additional = pd.DataFrame(
        [
            {
                "date": "2026-12-24",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_goals": 5,
                "away_goals": 0,
            }
        ]
    )

    data = pd.concat(
        [historical_matches, additional],
        ignore_index=True,
    )

    result = engine.analyze(
        data,
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-24",
    )

    assert result.data_quality["historical_rows_used"] == 6
    assert (
        result.data_quality[
            "future_or_fixture_date_rows_excluded"
        ]
        == 1
    )


def test_invalid_fixture_date_is_rejected(
    engine,
    historical_matches,
):
    with pytest.raises(FixtureDeepScanError):
        engine.analyze(
            historical_matches,
            "Arsenal",
            "Chelsea",
            fixture_date="not-a-date",
        )


def test_invalid_historical_dates_are_excluded_with_cutoff(
    engine,
    historical_matches,
):
    data = historical_matches.copy()
    data.loc[0, "date"] = "invalid-date"

    result = engine.analyze(
        data,
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-24",
    )

    assert result.data_quality["invalid_date_rows_excluded"] == 1
    assert result.data_quality["historical_rows_used"] == 5


# ---------------------------------------------------------
# NUMERICAL DATA QUALITY SCORE TESTS
# ---------------------------------------------------------

def test_data_quality_score_is_bounded(
    engine,
    historical_matches,
):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-24",
    )

    assert isinstance(result.data_quality_score, float)
    assert 0.0 <= result.data_quality_score <= 100.0


def test_data_quality_score_is_in_summary(
    engine,
    historical_matches,
):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-24",
    )

    summary = result.summary()

    assert "data_quality_score" in summary
    assert summary["data_quality_score"] == result.data_quality_score


# ---------------------------------------------------------
# ANALYSIS STATUS TESTS
# ---------------------------------------------------------

def test_analysis_status_distinguishes_mandatory_analyses(
    engine,
    historical_matches,
):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    assert "mandatory" in result.analysis_status
    assert "optional" in result.analysis_status

    assert result.analysis_status["mandatory"]["head_to_head"] in {
        "sufficient",
        "insufficient",
    }


def test_unvalidated_report_warns_about_point_in_time(
    engine,
    historical_matches,
):
    result = engine.analyze(
        historical_matches,
        "Arsenal",
        "Chelsea",
    )

    assert result.point_in_time_validated is False

    assert any(
        "Point-in-time validation was not performed" in warning
        for warning in result.warnings
    )


# ---------------------------------------------------------
# SIGNAL CONFLICT DETECTION TESTS
# ---------------------------------------------------------

def test_signal_conflicts_detect_opposing_metrics():
    comparisons = pd.DataFrame(
        [
            {
                "metric": "win_rate",
                "advantage": "home",
            },
            {
                "metric": "avg_goals_scored",
                "advantage": "home",
            },
            {
                "metric": "avg_goals_conceded",
                "advantage": "away",
            },
        ]
    )

    comparison = SimpleNamespace(
        comparisons=comparisons,
    )

    conflicts = FixtureDeepScanEngine._build_signal_conflicts(
        comparison
    )

    assert len(conflicts) == 1
    assert conflicts[0]["type"] == "opposing_metric_signals"
    assert (
        "win_rate"
        in conflicts[0]["home_favouring_metrics"]
    )
    assert (
        "avg_goals_conceded"
        in conflicts[0]["away_favouring_metrics"]
    )


def test_no_conflict_when_all_metrics_favour_same_team():
    comparisons = pd.DataFrame(
        [
            {
                "metric": "win_rate",
                "advantage": "home",
            },
            {
                "metric": "avg_goals_scored",
                "advantage": "home",
            },
        ]
    )

    comparison = SimpleNamespace(
        comparisons=comparisons,
    )

    conflicts = FixtureDeepScanEngine._build_signal_conflicts(
        comparison
    )

    assert conflicts == []


def test_conflict_detection_handles_missing_comparison():
    conflicts = FixtureDeepScanEngine._build_signal_conflicts(None)

    assert conflicts == []
