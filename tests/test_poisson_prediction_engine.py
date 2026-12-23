
import numpy as np
import pandas as pd
import pytest

from python.prediction.poisson_prediction_engine import (
    PoissonPredictionEngine,
    PoissonPredictionError,
    PoissonPredictionResult,
)


def make_matches():
    dates = pd.date_range("2026-01-01", periods=10, freq="2D")

    return pd.DataFrame(
        {
            "Date": dates,
            "HomeTeam": [
                "Arsenal", "Arsenal", "Arsenal", "Arsenal", "Arsenal",
                "Other1", "Other2", "Other3", "Other4", "Other5",
            ],
            "AwayTeam": [
                "Other1", "Other2", "Other3", "Other4", "Other5",
                "Chelsea", "Chelsea", "Chelsea", "Chelsea", "Chelsea",
            ],
            "FTHG": [2, 1, 3, 2, 1, 1, 0, 1, 2, 0],
            "FTAG": [0, 1, 1, 1, 0, 1, 2, 0, 2, 1],
        }
    )


def test_engine_initializes_with_defaults():
    engine = PoissonPredictionEngine()

    assert engine.max_matches == 20
    assert engine.minimum_matches == 5


def test_custom_constructor_values_are_supported():
    engine = PoissonPredictionEngine(
        max_matches=10,
        minimum_matches=3,
        probability_tolerance=1e-10,
    )

    assert engine.max_matches == 10
    assert engine.minimum_matches == 3
    assert engine.probability_tolerance == 1e-10


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "20", None])
def test_invalid_max_matches_raise_error(value):
    with pytest.raises(PoissonPredictionError):
        PoissonPredictionEngine(max_matches=value)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "5", None])
def test_invalid_minimum_matches_raise_error(value):
    with pytest.raises(PoissonPredictionError):
        PoissonPredictionEngine(minimum_matches=value)


def test_minimum_matches_cannot_exceed_max_matches():
    with pytest.raises(PoissonPredictionError):
        PoissonPredictionEngine(max_matches=5, minimum_matches=6)


@pytest.mark.parametrize(
    "value",
    [0, -1, 0.01, float("nan"), float("inf"), True],
)
def test_invalid_probability_tolerance_raise_error(value):
    with pytest.raises(PoissonPredictionError):
        PoissonPredictionEngine(probability_tolerance=value)


def test_non_dataframe_input_raises_error():
    with pytest.raises(PoissonPredictionError, match="DataFrame"):
        PoissonPredictionEngine().analyze([], "Arsenal", "Chelsea")


def test_missing_required_columns_raise_error():
    data = pd.DataFrame({"HomeTeam": ["Arsenal"]})

    with pytest.raises(PoissonPredictionError, match="missing required columns"):
        PoissonPredictionEngine().analyze(data, "Arsenal", "Chelsea")


def test_empty_dataframe_raises_error():
    data = pd.DataFrame(
        columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    )

    with pytest.raises(PoissonPredictionError, match="empty"):
        PoissonPredictionEngine().analyze(data, "Arsenal", "Chelsea")


@pytest.mark.parametrize(
    ("home_team", "away_team"),
    [
        ("", "Chelsea"),
        ("Arsenal", ""),
        (None, "Chelsea"),
        ("Arsenal", None),
    ],
)
def test_invalid_team_names_raise_error(home_team, away_team):
    with pytest.raises(PoissonPredictionError):
        PoissonPredictionEngine().analyze(
            make_matches(), home_team, away_team
        )


def test_same_home_and_away_team_raise_error():
    with pytest.raises(PoissonPredictionError, match="different teams"):
        PoissonPredictionEngine().analyze(
            make_matches(), "Arsenal", " Arsenal "
        )


def test_returns_prediction_result():
    result = PoissonPredictionEngine().analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        as_of_date="2026-02-01",
    )

    assert isinstance(result, PoissonPredictionResult)


def test_expected_goals_are_nonnegative():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert result.home_expected_goals >= 0
    assert result.away_expected_goals >= 0
    assert result.expected_total_goals >= 0


def test_expected_total_goals_equals_home_plus_away():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert result.expected_total_goals == pytest.approx(
        result.home_expected_goals + result.away_expected_goals
    )


def test_match_result_probabilities_sum_to_one():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    total = (
        result.home_win_probability
        + result.draw_probability
        + result.away_win_probability
    )

    assert total == pytest.approx(1.0, abs=1e-10)


def test_all_match_probabilities_are_between_zero_and_one():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    probabilities = [
        result.home_win_probability,
        result.draw_probability,
        result.away_win_probability,
        *result.over_under_probabilities.values(),
        *result.btts_probabilities.values(),
    ]

    assert all(0 <= value <= 1 for value in probabilities)


def test_over_under_probabilities_sum_to_one_for_each_line():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    for line in ("1_5", "2_5", "3_5"):
        total = (
            result.over_under_probabilities[f"over_{line}"]
            + result.over_under_probabilities[f"under_{line}"]
        )

        assert total == pytest.approx(1.0, abs=1e-10)


def test_btts_probabilities_sum_to_one():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert (
        result.btts_probabilities["yes"]
        + result.btts_probabilities["no"]
    ) == pytest.approx(1.0)


def test_scoreline_probabilities_sum_to_one():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert sum(result.scoreline_probabilities.values()) == pytest.approx(
        1.0, abs=1e-10
    )


def test_scoreline_probabilities_are_valid():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert result.scoreline_probabilities
    assert all(
        0 <= probability <= 1
        for probability in result.scoreline_probabilities.values()
    )


def test_most_likely_scoreline_exists_in_distribution():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert result.most_likely_scoreline in result.scoreline_probabilities
    assert result.most_likely_scoreline_probability == max(
        result.scoreline_probabilities.values()
    )


def test_probability_mass_covered_is_near_one():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert 0.999999 <= result.probability_mass_covered <= 1.0000001


def test_home_and_away_venue_match_counts_are_reported():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert result.data_quality["home_team_home_matches"] == 5
    assert result.data_quality["away_team_away_matches"] == 5


def test_insufficient_home_history_raises_error():
    data = make_matches().iloc[1:].copy()

    with pytest.raises(PoissonPredictionError, match="home matches"):
        PoissonPredictionEngine().analyze(
            data, "Arsenal", "Chelsea"
        )


def test_insufficient_away_history_raises_error():
    data = make_matches().iloc[:9].copy()

    with pytest.raises(PoissonPredictionError, match="away matches"):
        PoissonPredictionEngine().analyze(
            data, "Arsenal", "Chelsea"
        )


def test_as_of_date_excludes_matches_on_and_after_cutoff():
    data = make_matches()

    extra_matches = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                ["2026-01-21", "2026-01-23"]
            ),
            "HomeTeam": ["Arsenal", "Other6"],
            "AwayTeam": ["Other6", "Chelsea"],
            "FTHG": [2, 1],
            "FTAG": [0, 1],
        }
    )

    data = pd.concat(
        [data, extra_matches],
        ignore_index=True,
    )

    result = PoissonPredictionEngine().analyze(
        data,
        "Arsenal",
        "Chelsea",
        as_of_date="2026-01-21",
    )

    assert result.data_quality["prediction_cutoff_applied"] is True
    assert (
        result.data_quality[
            "matches_on_or_after_cutoff_excluded"
        ] == 2
    )
    assert result.data_quality["home_team_home_matches"] == 5
    assert result.data_quality["away_team_away_matches"] == 5

def test_invalid_as_of_date_raises_error():
    with pytest.raises(PoissonPredictionError, match="as_of_date"):
        PoissonPredictionEngine().analyze(
            make_matches(),
            "Arsenal",
            "Chelsea",
            as_of_date="not-a-date",
        )


def test_invalid_historical_rows_are_rejected():
    data = make_matches()

    invalid_match = pd.DataFrame(
        {
            "Date": ["2026-01-22"],
            "HomeTeam": ["Other7"],
            "AwayTeam": ["Other8"],
            "FTHG": ["invalid"],
            "FTAG": [1],
        }
    )

    data = pd.concat(
        [data, invalid_match],
        ignore_index=True,
    )

    result = PoissonPredictionEngine().analyze(
        data,
        "Arsenal",
        "Chelsea",
    )

    assert result.data_quality["rejected_invalid_matches"] == 1

def test_fractional_goals_are_rejected():
    data = make_matches()

    invalid_match = pd.DataFrame(
        {
            "Date": ["2026-01-22"],
            "HomeTeam": ["Other7"],
            "AwayTeam": ["Other8"],
            "FTHG": [1.5],
            "FTAG": [1],
        }
    )

    data = pd.concat(
        [data, invalid_match],
        ignore_index=True,
    )

    result = PoissonPredictionEngine().analyze(
        data,
        "Arsenal",
        "Chelsea",
    )

    assert result.data_quality["rejected_invalid_matches"] == 1


def test_duplicate_fixtures_are_removed():
    data = make_matches()
    data = pd.concat([data, data.iloc[[0]]], ignore_index=True)

    result = PoissonPredictionEngine().analyze(
        data, "Arsenal", "Chelsea"
    )

    assert result.data_quality["duplicate_matches_removed"] == 1


def test_team_matching_is_case_insensitive_and_ignores_spaces():
    data = make_matches()
    data["HomeTeam"] = data["HomeTeam"].replace("Arsenal", "ARSENAL")
    data["AwayTeam"] = data["AwayTeam"].replace("Chelsea", "CHEL SEA")

    result = PoissonPredictionEngine().analyze(
        data, "Arsenal", "Chelsea"
    )

    assert result.home_team == "Arsenal"
    assert result.away_team == "Chelsea"


def test_summary_returns_dictionary():
    result = PoissonPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    summary = result.summary()

    assert isinstance(summary, dict)
    assert summary["home_team"] == "Arsenal"
    assert summary["away_team"] == "Chelsea"
    assert "home_win_probability" in summary
    assert "scoreline_probabilities" not in summary


def test_poisson_distribution_with_zero_expected_goals():
    probabilities = PoissonPredictionEngine._poisson_probabilities(
        0.0, 1e-12
    )

    assert np.array_equal(probabilities, np.array([1.0]))


def test_poisson_distribution_sums_to_one():
    probabilities = PoissonPredictionEngine._poisson_probabilities(
        2.5, 1e-12
    )

    assert probabilities.sum() == pytest.approx(1.0)


def test_poisson_distribution_rejects_invalid_expected_goals():
    for value in (-1, float("nan"), float("inf"), 101):
        with pytest.raises(PoissonPredictionError):
            PoissonPredictionEngine._poisson_probabilities(
                value, 1e-12
            )
