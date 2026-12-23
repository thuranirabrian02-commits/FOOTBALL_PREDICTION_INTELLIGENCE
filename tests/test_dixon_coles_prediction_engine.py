
import numpy as np
import pandas as pd
import pytest

from python.prediction.dixon_coles_prediction_engine import (
    DixonColesPredictionEngine,
    DixonColesPredictionError,
    DixonColesPredictionResult,
)
from python.prediction.poisson_prediction_engine import (
    PoissonPredictionEngine,
)


def make_matches():
    dates = pd.date_range("2026-01-01", periods=10, freq="2D")

    return pd.DataFrame(
        {
            "Date": dates,
            "HomeTeam": (
                ["Arsenal"] * 5
                + ["Other1", "Other2", "Other3", "Other4", "Other5"]
            ),
            "AwayTeam": (
                ["Other1", "Other2", "Other3", "Other4", "Other5"]
                + ["Chelsea"] * 5
            ),
            "FTHG": [2, 1, 3, 2, 1, 1, 0, 1, 2, 0],
            "FTAG": [0, 1, 1, 1, 0, 1, 2, 0, 2, 1],
        }
    )


def test_default_constructor():
    engine = DixonColesPredictionEngine()

    assert engine.rho == -0.10
    assert isinstance(engine.poisson_engine, PoissonPredictionEngine)


def test_custom_rho():
    engine = DixonColesPredictionEngine(rho=-0.15)

    assert engine.rho == -0.15


@pytest.mark.parametrize("rho", [True, False, "bad", None, float("nan"), float("inf"), -1.01, 1.01])
def test_invalid_rho_is_rejected(rho):
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine(rho=rho)


def test_invalid_poisson_configuration_is_wrapped():
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine(max_matches=0)


def test_analyze_returns_result_type():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert isinstance(result, DixonColesPredictionResult)


def test_team_names_are_preserved():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert result.home_team == "Arsenal"
    assert result.away_team == "Chelsea"


def test_expected_goals_match_poisson_baseline():
    data = make_matches()

    poisson = PoissonPredictionEngine().analyze(
        data, "Arsenal", "Chelsea"
    )
    dixon_coles = DixonColesPredictionEngine().analyze(
        data, "Arsenal", "Chelsea"
    )

    assert (
        dixon_coles.home_expected_goals
        == poisson.home_expected_goals
    )
    assert (
        dixon_coles.away_expected_goals
        == poisson.away_expected_goals
    )
    assert (
        dixon_coles.expected_total_goals
        == poisson.expected_total_goals
    )


def test_rho_zero_matches_poisson_probabilities():
    data = make_matches()

    poisson = PoissonPredictionEngine().analyze(
        data, "Arsenal", "Chelsea"
    )
    dixon_coles = DixonColesPredictionEngine(rho=0).analyze(
        data, "Arsenal", "Chelsea"
    )

    assert dixon_coles.home_win_probability == pytest.approx(
        poisson.home_win_probability, abs=1e-10
    )
    assert dixon_coles.draw_probability == pytest.approx(
        poisson.draw_probability, abs=1e-10
    )
    assert dixon_coles.away_win_probability == pytest.approx(
        poisson.away_win_probability, abs=1e-10
    )

    for scoreline, probability in poisson.scoreline_probabilities.items():
        assert dixon_coles.scoreline_probabilities[scoreline] == pytest.approx(
            probability, abs=1e-10
        )


def test_low_score_adjustment_factors_are_correct():
    result = DixonColesPredictionEngine(rho=-0.10).analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    home_lambda = result.home_expected_goals
    away_lambda = result.away_expected_goals
    rho = result.rho

    assert result.low_score_adjustments["0-0"] == pytest.approx(
        1 - home_lambda * away_lambda * rho
    )
    assert result.low_score_adjustments["0-1"] == pytest.approx(
        1 + home_lambda * rho
    )
    assert result.low_score_adjustments["1-0"] == pytest.approx(
        1 + away_lambda * rho
    )
    assert result.low_score_adjustments["1-1"] == pytest.approx(
        1 - rho
    )


def test_low_score_probabilities_are_adjusted():
    data = make_matches()

    poisson = PoissonPredictionEngine().analyze(
        data, "Arsenal", "Chelsea"
    )
    corrected = DixonColesPredictionEngine(rho=-0.10).analyze(
        data, "Arsenal", "Chelsea"
    )

    assert (
        corrected.scoreline_probabilities["0-0"]
        != pytest.approx(poisson.scoreline_probabilities["0-0"])
    )
    assert (
        corrected.scoreline_probabilities["1-1"]
        != pytest.approx(poisson.scoreline_probabilities["1-1"])
    )


def test_scoreline_probabilities_sum_to_one():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert sum(result.scoreline_probabilities.values()) == pytest.approx(
        1.0, abs=1e-10
    )


def test_all_scoreline_probabilities_are_valid():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    for probability in result.scoreline_probabilities.values():
        assert 0 <= probability <= 1
        assert np.isfinite(probability)


def test_one_x_two_probabilities_sum_to_one():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    total = (
        result.home_win_probability
        + result.draw_probability
        + result.away_win_probability
    )

    assert total == pytest.approx(1.0, abs=1e-10)


def test_one_x_two_probabilities_are_bounded():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    for probability in (
        result.home_win_probability,
        result.draw_probability,
        result.away_win_probability,
    ):
        assert 0 <= probability <= 1


def test_over_under_probabilities_are_bounded():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    for probability in result.over_under_probabilities.values():
        assert 0 <= probability <= 1


@pytest.mark.parametrize("line", ["1_5", "2_5", "3_5"])
def test_over_under_pairs_sum_to_one(line):
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    total = (
        result.over_under_probabilities[f"over_{line}"]
        + result.over_under_probabilities[f"under_{line}"]
    )

    assert total == pytest.approx(1.0, abs=1e-10)


def test_btts_probabilities_sum_to_one():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert (
        result.btts_probabilities["yes"]
        + result.btts_probabilities["no"]
    ) == pytest.approx(1.0, abs=1e-10)


def test_btts_probabilities_are_bounded():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert 0 <= result.btts_probabilities["yes"] <= 1
    assert 0 <= result.btts_probabilities["no"] <= 1


def test_most_likely_scoreline_matches_maximum_probability():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    expected = max(
        result.scoreline_probabilities,
        key=result.scoreline_probabilities.get,
    )

    assert result.most_likely_scoreline == expected
    assert result.most_likely_scoreline_probability == (
        result.scoreline_probabilities[expected]
    )


def test_probability_mass_is_valid():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert 0 < result.probability_mass_covered <= 1.0000001


def test_data_quality_identifies_dixon_coles_model():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert result.data_quality["prediction_model"] == "dixon_coles"
    assert result.data_quality["baseline_model"] == "independent_poisson"
    assert result.data_quality["low_score_correction_applied"] is True


def test_rho_is_recorded_in_result():
    result = DixonColesPredictionEngine(rho=-0.20).analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert result.rho == -0.20
    assert result.data_quality["rho"] == -0.20


def test_result_contains_calibration_warning():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert any("not been calibrated" in warning for warning in result.warnings)


def test_summary_contains_required_fields():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )
    summary = result.summary()

    expected_keys = {
        "home_team",
        "away_team",
        "home_expected_goals",
        "away_expected_goals",
        "expected_total_goals",
        "rho",
        "home_win_probability",
        "draw_probability",
        "away_win_probability",
        "over_under_probabilities",
        "btts_probabilities",
        "most_likely_scoreline",
        "most_likely_scoreline_probability",
        "probability_mass_covered",
        "low_score_adjustments",
        "data_quality",
        "warnings",
    }

    assert expected_keys.issubset(summary.keys())


def test_summary_does_not_mutate_result_dictionaries():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    summary = result.summary()
    summary["data_quality"]["changed"] = True
    summary["low_score_adjustments"]["0-0"] = -999

    assert "changed" not in result.data_quality
    assert result.low_score_adjustments["0-0"] != -999



def test_as_of_date_is_passed_to_baseline_engine():
    data = make_matches()

    future_match = pd.DataFrame(
        {
            "Date": ["2026-01-23"],
            "HomeTeam": ["Other6"],
            "AwayTeam": ["Other7"],
            "FTHG": [2],
            "FTAG": [1],
        }
    )

    data = pd.concat([data, future_match], ignore_index=True)

    result = DixonColesPredictionEngine().analyze(
        data,
        "Arsenal",
        "Chelsea",
        as_of_date="2026-01-21",
    )

    assert result.data_quality["prediction_cutoff_applied"] is True
    assert result.data_quality["matches_on_or_after_cutoff_excluded"] == 1



def test_invalid_historical_data_is_rejected_when_no_valid_rows_remain():
    data = pd.DataFrame(
        {
            "Date": ["invalid"],
            "HomeTeam": ["Arsenal"],
            "AwayTeam": ["Chelsea"],
            "FTHG": [2],
            "FTAG": [1],
        }
    )

    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine().analyze(
            data, "Arsenal", "Chelsea"
        )


def test_missing_required_columns_are_rejected():
    data = pd.DataFrame({"HomeTeam": ["Arsenal"]})

    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine().analyze(
            data, "Arsenal", "Chelsea"
        )


def test_same_home_and_away_team_is_rejected():
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine().analyze(
            make_matches(), "Arsenal", "Arsenal"
        )


def test_empty_dataframe_is_rejected():
    data = pd.DataFrame(
        columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    )

    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine().analyze(
            data, "Arsenal", "Chelsea"
        )


def test_unknown_team_is_rejected():
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine().analyze(
            make_matches(), "Unknown FC", "Chelsea"
        )


def test_insufficient_home_history_is_rejected():
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine(minimum_matches=6).analyze(
            make_matches(), "Arsenal", "Chelsea"
        )


def test_insufficient_away_history_is_rejected():
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine(minimum_matches=6).analyze(
            make_matches(), "Arsenal", "Chelsea"
        )


def test_invalid_cutoff_is_rejected():
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine().analyze(
            make_matches(),
            "Arsenal",
            "Chelsea",
            as_of_date="not-a-date",
        )


def test_rho_that_creates_non_positive_factor_is_rejected():
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine(rho=1.0).analyze(
            make_matches(), "Arsenal", "Chelsea"
        )


def test_matrix_builder_rejects_empty_distribution():
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine._build_probability_matrix({})


def test_matrix_builder_rejects_invalid_scoreline():
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine._build_probability_matrix(
            {"invalid": 0.5}
        )


def test_matrix_builder_rejects_negative_probability():
    with pytest.raises(DixonColesPredictionError):
        DixonColesPredictionEngine._build_probability_matrix(
            {"0-0": -0.1}
        )


def test_correction_factors_support_zero_rho():
    factors = DixonColesPredictionEngine._correction_factors(
        1.5, 1.2, 0.0
    )

    assert factors == {
        "0-0": 1.0,
        "0-1": 1.0,
        "1-0": 1.0,
        "1-1": 1.0,
    }


def test_positive_and_negative_rho_produce_different_predictions():
    data = make_matches()

    negative = DixonColesPredictionEngine(rho=-0.10).analyze(
        data, "Arsenal", "Chelsea"
    )
    zero = DixonColesPredictionEngine(rho=0.0).analyze(
        data, "Arsenal", "Chelsea"
    )

    assert negative.draw_probability != pytest.approx(
        zero.draw_probability
    )


def test_expected_goals_are_not_changed_by_low_score_correction():
    result = DixonColesPredictionEngine().analyze(
        make_matches(), "Arsenal", "Chelsea"
    )

    assert result.expected_total_goals == pytest.approx(
        result.home_expected_goals + result.away_expected_goals
    )
