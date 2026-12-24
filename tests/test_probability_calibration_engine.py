
import numpy as np
import pandas as pd
import pytest

from python.prediction.probability_calibration_engine import (
    CalibrationMetrics,
    ProbabilityCalibrationEngine,
    ProbabilityCalibrationError,
)


def make_binary_history(n=60):
    probabilities = np.linspace(0.05, 0.95, n)
    outcomes = (probabilities >= 0.50).astype(int)

    prediction_dates = pd.date_range(
        "2025-01-01", periods=n, freq="D"
    )
    event_dates = prediction_dates + pd.Timedelta(days=1)
    as_of_date = event_dates[-1] + pd.Timedelta(days=1)

    return (
        probabilities,
        outcomes,
        prediction_dates,
        event_dates,
        as_of_date,
    )


def make_multiclass_history(n=60):
    outcomes = np.arange(n) % 3

    probabilities = np.zeros((n, 3), dtype=float)

    for index, outcome in enumerate(outcomes):
        probabilities[index] = [0.15, 0.15, 0.15]
        probabilities[index, outcome] = 0.70

    prediction_dates = pd.date_range(
        "2025-01-01", periods=n, freq="D"
    )
    event_dates = prediction_dates + pd.Timedelta(days=1)
    as_of_date = event_dates[-1] + pd.Timedelta(days=1)

    return (
        probabilities,
        outcomes,
        prediction_dates,
        event_dates,
        as_of_date,
    )


def test_default_constructor():
    engine = ProbabilityCalibrationEngine()

    assert engine.minimum_samples == 30
    assert engine.calibration_bins == 10
    assert engine.epsilon == pytest.approx(1e-7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum_samples": 0},
        {"minimum_samples": 9},
        {"minimum_samples": True},
        {"calibration_bins": 1},
        {"calibration_bins": 101},
        {"calibration_bins": True},
        {"epsilon": 0},
        {"epsilon": 0.01},
        {"epsilon": float("nan")},
    ],
)
def test_invalid_constructor_arguments_are_rejected(kwargs):
    with pytest.raises(ProbabilityCalibrationError):
        ProbabilityCalibrationEngine(**kwargs)


def test_binary_fit_returns_metrics():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    result = engine.fit_binary(
        "BTTS",
        p,
        y,
        prediction_dates,
        event_dates,
        cutoff,
    )

    assert isinstance(result, CalibrationMetrics)
    assert result.sample_count == 60


def test_binary_fit_records_model():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    engine.fit_binary(
        "BTTS",
        p,
        y,
        prediction_dates,
        event_dates,
        cutoff,
    )

    info = engine.get_model_info()

    assert "btts" in info["binary_models"]
    assert info["binary_models"]["btts"]["method"] == (
        "isotonic_regression"
    )
    assert info["binary_models"]["btts"]["training_samples"] == 60


def test_binary_market_names_are_case_insensitive():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    engine.fit_binary(
        "BTTS", p, y, prediction_dates, event_dates, cutoff
    )

    result = engine.calibrate_binary("btts", [0.2, 0.8])

    assert len(result) == 2


def test_binary_calibration_returns_valid_probabilities():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    engine.fit_binary(
        "over_2_5",
        p,
        y,
        prediction_dates,
        event_dates,
        cutoff,
    )

    result = engine.calibrate_binary(
        "over_2_5", [0.1, 0.3, 0.5, 0.7, 0.9]
    )

    assert np.isfinite(result).all()
    assert (result >= 0).all()
    assert (result <= 1).all()


def test_binary_calibration_is_monotonic():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    engine.fit_binary(
        "btts", p, y, prediction_dates, event_dates, cutoff
    )

    result = engine.calibrate_binary(
        "btts", np.linspace(0, 1, 101)
    )

    assert np.all(np.diff(result) >= -1e-12)


def test_binary_model_must_be_fitted_before_use():
    engine = ProbabilityCalibrationEngine()

    with pytest.raises(ProbabilityCalibrationError):
        engine.calibrate_binary("btts", [0.4, 0.6])


def test_binary_fit_rejects_too_few_samples():
    engine = ProbabilityCalibrationEngine(minimum_samples=30)

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_binary(
            "btts",
            [0.2, 0.8],
            [0, 1],
            ["2025-01-01", "2025-01-02"],
            ["2025-01-02", "2025-01-03"],
            "2025-02-01",
        )


def test_binary_fit_rejects_one_outcome_class():
    engine = ProbabilityCalibrationEngine()
    p, _, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_binary(
            "btts",
            p,
            np.ones(len(p)),
            prediction_dates,
            event_dates,
            cutoff,
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        [0.1, 1.2],
        [-0.1, 0.5],
        [0.2, float("nan")],
        [0.2, float("inf")],
    ],
)
def test_binary_fit_rejects_invalid_probabilities(probabilities):
    engine = ProbabilityCalibrationEngine()

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_binary(
            "btts",
            probabilities,
            [0, 1],
            ["2025-01-01", "2025-01-02"],
            ["2025-01-02", "2025-01-03"],
            "2025-02-01",
        )


def test_binary_fit_rejects_invalid_outcomes():
    engine = ProbabilityCalibrationEngine()
    p, _, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_binary(
            "btts",
            p,
            np.full(len(p), 2),
            prediction_dates,
            event_dates,
            cutoff,
        )


def test_binary_fit_rejects_mismatched_lengths():
    engine = ProbabilityCalibrationEngine()

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_binary(
            "btts",
            [0.2, 0.8],
            [0, 1, 0],
            ["2025-01-01", "2025-01-02"],
            ["2025-01-02", "2025-01-03"],
            "2025-02-01",
        )


def test_binary_fit_rejects_invalid_market_name():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_binary(
            " ",
            p,
            y,
            prediction_dates,
            event_dates,
            cutoff,
        )


def test_prediction_must_precede_fixture():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    event_dates = prediction_dates.copy()

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_binary(
            "btts",
            p,
            y,
            prediction_dates,
            event_dates,
            cutoff,
        )


def test_calibration_fixture_must_precede_cutoff():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, _ = (
        make_binary_history()
    )

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_binary(
            "btts",
            p,
            y,
            prediction_dates,
            event_dates,
            event_dates[-1],
        )


def test_invalid_dates_are_rejected():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    prediction_dates = list(prediction_dates)
    prediction_dates[0] = "not-a-date"

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_binary(
            "btts",
            p,
            y,
            prediction_dates,
            event_dates,
            cutoff,
        )


def test_mismatched_date_lengths_are_rejected():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_binary_history()
    )

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_binary(
            "btts",
            p,
            y,
            prediction_dates[:-1],
            event_dates,
            cutoff,
        )


def test_binary_evaluation_returns_metrics():
    engine = ProbabilityCalibrationEngine()

    result = engine.evaluate_binary(
        [0.2, 0.8, 0.3, 0.7],
        [0, 1, 0, 1],
    )

    assert isinstance(result, CalibrationMetrics)
    assert result.sample_count == 4


def test_binary_brier_score_is_correct():
    engine = ProbabilityCalibrationEngine()

    result = engine.evaluate_binary(
        [0.2, 0.8],
        [0, 1],
    )

    assert result.brier_score == pytest.approx(0.04)


def test_binary_metrics_are_non_negative():
    engine = ProbabilityCalibrationEngine()

    result = engine.evaluate_binary(
        [0.2, 0.8, 0.3, 0.7],
        [0, 1, 0, 1],
    )

    assert result.brier_score >= 0
    assert result.log_loss >= 0
    assert result.expected_calibration_error >= 0


def test_binary_evaluation_rejects_invalid_input():
    engine = ProbabilityCalibrationEngine()

    with pytest.raises(ProbabilityCalibrationError):
        engine.evaluate_binary([0.2, 1.2], [0, 1])


def test_multiclass_fit_returns_metrics():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    result = engine.fit_multiclass(
        "1x2",
        p,
        y,
        prediction_dates,
        event_dates,
        cutoff,
    )

    assert isinstance(result, CalibrationMetrics)
    assert result.sample_count == 60


def test_multiclass_fit_records_model():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    engine.fit_multiclass(
        "1x2", p, y, prediction_dates, event_dates, cutoff
    )

    info = engine.get_model_info()

    assert "1x2" in info["multiclass_models"]
    assert info["multiclass_models"]["1x2"]["method"] == (
        "temperature_scaling"
    )
    assert info["multiclass_models"]["1x2"]["training_samples"] == 60


def test_multiclass_temperature_is_positive():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    engine.fit_multiclass(
        "1x2", p, y, prediction_dates, event_dates, cutoff
    )

    temperature = engine.get_model_info()["multiclass_models"][
        "1x2"
    ]["temperature"]

    assert temperature > 0


def test_multiclass_calibration_returns_three_probabilities():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    engine.fit_multiclass(
        "1x2", p, y, prediction_dates, event_dates, cutoff
    )

    result = engine.calibrate_multiclass(
        "1x2", [[0.5, 0.3, 0.2]]
    )

    assert result.shape == (1, 3)


def test_multiclass_probabilities_sum_to_one():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    engine.fit_multiclass(
        "1x2", p, y, prediction_dates, event_dates, cutoff
    )

    result = engine.calibrate_multiclass(
        "1x2",
        [[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]],
    )

    assert np.allclose(result.sum(axis=1), 1.0)


def test_multiclass_probabilities_are_bounded():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    engine.fit_multiclass(
        "1x2", p, y, prediction_dates, event_dates, cutoff
    )

    result = engine.calibrate_multiclass(
        "1x2", [[0.5, 0.3, 0.2]]
    )

    assert (result >= 0).all()
    assert (result <= 1).all()


def test_multiclass_model_must_be_fitted_before_use():
    engine = ProbabilityCalibrationEngine()

    with pytest.raises(ProbabilityCalibrationError):
        engine.calibrate_multiclass("1x2", [[0.4, 0.3, 0.3]])


def test_multiclass_fit_rejects_wrong_shape():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_multiclass(
            "1x2",
            p[:, :2],
            y,
            prediction_dates,
            event_dates,
            cutoff,
        )


def test_multiclass_fit_rejects_missing_class():
    engine = ProbabilityCalibrationEngine()
    p, _, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    outcomes = np.zeros(len(p), dtype=int)

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_multiclass(
            "1x2",
            p,
            outcomes,
            prediction_dates,
            event_dates,
            cutoff,
        )


def test_multiclass_fit_rejects_invalid_outcomes():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    y[0] = 3

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_multiclass(
            "1x2",
            p,
            y,
            prediction_dates,
            event_dates,
            cutoff,
        )


def test_multiclass_fit_rejects_zero_probability_rows():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    p[0] = [0, 0, 0]

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_multiclass(
            "1x2",
            p,
            y,
            prediction_dates,
            event_dates,
            cutoff,
        )


def test_multiclass_fit_rejects_invalid_probabilities():
    engine = ProbabilityCalibrationEngine()
    p, y, prediction_dates, event_dates, cutoff = (
        make_multiclass_history()
    )

    p[0, 0] = 1.5

    with pytest.raises(ProbabilityCalibrationError):
        engine.fit_multiclass(
            "1x2",
            p,
            y,
            prediction_dates,
            event_dates,
            cutoff,
        )


def test_multiclass_evaluation_returns_metrics():
    engine = ProbabilityCalibrationEngine()

    result = engine.evaluate_multiclass(
        [
            [0.7, 0.2, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
        ],
        [0, 1, 2],
    )

    assert isinstance(result, CalibrationMetrics)
    assert result.sample_count == 3


def test_multiclass_brier_score_is_correct():
    engine = ProbabilityCalibrationEngine()

    result = engine.evaluate_multiclass(
        [[0.7, 0.2, 0.1]],
        [0],
    )

    assert result.brier_score == pytest.approx(0.14)


def test_multiclass_metrics_are_non_negative():
    engine = ProbabilityCalibrationEngine()

    result = engine.evaluate_multiclass(
        [
            [0.7, 0.2, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
        ],
        [0, 1, 2],
    )

    assert result.brier_score >= 0
    assert result.log_loss >= 0
    assert result.expected_calibration_error >= 0


def test_multiclass_evaluation_rejects_invalid_input():
    engine = ProbabilityCalibrationEngine()

    with pytest.raises(ProbabilityCalibrationError):
        engine.evaluate_multiclass(
            [[0.5, 0.5]],
            [0],
        )


def test_metrics_summary_contains_all_metrics():
    result = CalibrationMetrics(
        sample_count=10,
        brier_score=0.2,
        log_loss=0.5,
        expected_calibration_error=0.1,
    )

    summary = result.summary()

    assert summary == {
        "sample_count": 10,
        "brier_score": 0.2,
        "log_loss": 0.5,
        "expected_calibration_error": 0.1,
    }


def test_get_model_info_starts_empty():
    engine = ProbabilityCalibrationEngine()

    assert engine.get_model_info() == {
        "binary_models": {},
        "multiclass_models": {},
    }
