
import pytest

from python.prediction.prediction_drift_monitoring_engine import (
    PredictionDriftMonitoringEngine,
    PredictionDriftMonitoringError,
)


@pytest.fixture
def engine():
    return PredictionDriftMonitoringEngine(
        minimum_baseline_predictions=10,
        minimum_current_predictions=5,
        warning_mean_shift=0.05,
        high_mean_shift=0.10,
        warning_psi=0.10,
        high_psi=0.25,
        number_of_bins=10,
    )


def make_predictions(
    probabilities,
    model_name="Poisson",
    market="1X2",
    outcome="HOME",
):
    return [
        {
            "model_name": model_name,
            "market": market,
            "outcome": outcome,
            "probability": probability,
        }
        for probability in probabilities
    ]


def test_empty_input_returns_insufficient_data(engine):
    result = engine.analyze([], [])

    assert result.comparison_count == 0
    assert result.stable_count == 0
    assert result.warning_count == 0
    assert result.high_drift_count == 0
    assert result.insufficient_count == 0
    assert result.average_absolute_shift is None
    assert result.overall_status == "INSUFFICIENT_DATA"


def test_identical_distributions_are_stable(engine):
    probabilities = [
        0.45, 0.48, 0.50, 0.52, 0.55,
        0.47, 0.49, 0.51, 0.53, 0.50,
    ]

    baseline = make_predictions(probabilities)
    current = make_predictions(probabilities)

    result = engine.analyze(baseline, current)

    assert result.comparison_count == 1
    assert result.stable_count == 1
    assert result.warning_count == 0
    assert result.high_drift_count == 0
    assert result.overall_status == "STABLE"

    item = result.results[0]

    assert item.mean_probability_shift == pytest.approx(0)
    assert item.population_stability_index == pytest.approx(0)


def test_small_mean_shift_produces_warning(engine):
    baseline = make_predictions([0.50] * 10)
    current = make_predictions([0.56] * 5)

    result = engine.analyze(baseline, current)

    assert result.warning_count == 1
    assert result.high_drift_count == 0
    assert result.overall_status == "WARNING"

    item = result.results[0]

    assert item.mean_probability_shift == pytest.approx(0.06)
    assert item.drift_status == "WARNING"


def test_large_mean_shift_produces_high_drift(engine):
    baseline = make_predictions([0.40] * 10)
    current = make_predictions([0.55] * 5)

    result = engine.analyze(baseline, current)

    assert result.high_drift_count == 1
    assert result.overall_status == "HIGH_DRIFT"

    item = result.results[0]

    assert item.mean_probability_shift == pytest.approx(0.15)
    assert item.drift_status == "HIGH_DRIFT"


def test_negative_probability_shift_is_detected(engine):
    baseline = make_predictions([0.70] * 10)
    current = make_predictions([0.58] * 5)

    result = engine.analyze(baseline, current)

    item = result.results[0]

    assert item.mean_probability_shift == pytest.approx(-0.12)
    assert item.mean_absolute_shift == pytest.approx(0.12)
    assert item.drift_status == "HIGH_DRIFT"


def test_psi_detects_distribution_change(engine):
    baseline = make_predictions([0.20] * 10)
    current = make_predictions([0.80] * 5)

    result = engine.analyze(baseline, current)

    item = result.results[0]

    assert item.population_stability_index > 0.25
    assert item.drift_status == "HIGH_DRIFT"


def test_mean_shift_can_be_zero_while_psi_detects_drift(engine):
    baseline = make_predictions(
        [0.20] * 5 + [0.80] * 5
    )

    current = make_predictions(
        [0.50] * 5
    )

    result = engine.analyze(baseline, current)

    item = result.results[0]

    assert item.mean_probability_shift == pytest.approx(0)
    assert item.population_stability_index > 0
    assert item.drift_status in {"WARNING", "HIGH_DRIFT"}


def test_insufficient_baseline_sample_is_reported(engine):
    baseline = make_predictions([0.50] * 5)
    current = make_predictions([0.50] * 5)

    result = engine.analyze(baseline, current)

    item = result.results[0]

    assert item.baseline_count == 5
    assert item.current_count == 5
    assert item.drift_status == "INSUFFICIENT_DATA"
    assert item.mean_probability_shift is None
    assert result.insufficient_count == 1


def test_insufficient_current_sample_is_reported(engine):
    baseline = make_predictions([0.50] * 10)
    current = make_predictions([0.50] * 3)

    result = engine.analyze(baseline, current)

    item = result.results[0]

    assert item.drift_status == "INSUFFICIENT_DATA"
    assert item.mean_probability_shift is None
    assert any(
        "Current prediction sample" in reason
        for reason in item.reasons
    )


def test_baseline_only_group_is_insufficient(engine):
    baseline = make_predictions(
        [0.50] * 10,
        model_name="Poisson",
    )

    result = engine.analyze(baseline, [])

    assert result.comparison_count == 1
    assert result.insufficient_count == 1
    assert result.results[0].current_count == 0
    assert result.overall_status == "INSUFFICIENT_DATA"


def test_current_only_group_is_insufficient(engine):
    current = make_predictions(
        [0.50] * 5,
        model_name="DixonColes",
    )

    result = engine.analyze([], current)

    assert result.comparison_count == 1
    assert result.insufficient_count == 1
    assert result.results[0].baseline_count == 0
    assert result.overall_status == "INSUFFICIENT_DATA"


def test_groups_are_separated_by_model(engine):
    baseline = (
        make_predictions(
            [0.50] * 10,
            model_name="Poisson",
        )
        + make_predictions(
            [0.50] * 10,
            model_name="DixonColes",
        )
    )

    current = (
        make_predictions(
            [0.50] * 5,
            model_name="Poisson",
        )
        + make_predictions(
            [0.70] * 5,
            model_name="DixonColes",
        )
    )

    result = engine.analyze(baseline, current)

    assert result.comparison_count == 2

    statuses = {
        item.model_name: item.drift_status
        for item in result.results
    }

    assert statuses["Poisson"] == "STABLE"
    assert statuses["DixonColes"] == "HIGH_DRIFT"


def test_groups_are_separated_by_market(engine):
    baseline = (
        make_predictions(
            [0.50] * 10,
            market="1X2",
        )
        + make_predictions(
            [0.40] * 10,
            market="OVER_2_5",
        )
    )

    current = (
        make_predictions(
            [0.50] * 5,
            market="1X2",
        )
        + make_predictions(
            [0.60] * 5,
            market="OVER_2_5",
        )
    )

    result = engine.analyze(baseline, current)

    assert result.comparison_count == 2

    statuses = {
        item.market: item.drift_status
        for item in result.results
    }

    assert statuses["1X2"] == "STABLE"
    assert statuses["OVER_2_5"] == "HIGH_DRIFT"


def test_groups_are_separated_by_outcome(engine):
    baseline = (
        make_predictions(
            [0.50] * 10,
            outcome="HOME",
        )
        + make_predictions(
            [0.30] * 10,
            outcome="AWAY",
        )
    )

    current = (
        make_predictions(
            [0.50] * 5,
            outcome="HOME",
        )
        + make_predictions(
            [0.36] * 5,
            outcome="AWAY",
        )
    )

    result = engine.analyze(baseline, current)

    assert result.comparison_count == 2

    statuses = {
        item.outcome: item.drift_status
        for item in result.results
    }

    assert statuses["HOME"] == "STABLE"
    assert statuses["AWAY"] == "WARNING"


def test_summary_average_shift_ignores_insufficient_groups(engine):
    baseline = (
        make_predictions(
            [0.50] * 10,
            market="1X2",
        )
        + make_predictions(
            [0.50] * 5,
            market="OVER_2_5",
        )
    )

    current = (
        make_predictions(
            [0.60] * 5,
            market="1X2",
        )
        + make_predictions(
            [0.60] * 5,
            market="OVER_2_5",
        )
    )

    result = engine.analyze(baseline, current)

    assert result.insufficient_count == 1
    assert result.average_absolute_shift == pytest.approx(0.10)


def test_probability_zero_and_one_are_valid(engine):
    baseline = make_predictions([0.0, 1.0] * 5)
    current = make_predictions([0.0, 1.0, 0.0, 1.0, 0.0])

    result = engine.analyze(baseline, current)

    assert result.comparison_count == 1
    assert result.results[0].population_stability_index is not None


def test_invalid_probability_above_one_is_rejected(engine):
    baseline = make_predictions([0.50] * 10)
    current = make_predictions([1.01] * 5)

    with pytest.raises(PredictionDriftMonitoringError):
        engine.analyze(baseline, current)


def test_invalid_negative_probability_is_rejected(engine):
    baseline = make_predictions([0.50] * 10)
    current = make_predictions([-0.01] * 5)

    with pytest.raises(PredictionDriftMonitoringError):
        engine.analyze(baseline, current)


def test_nan_probability_is_rejected(engine):
    baseline = make_predictions([0.50] * 10)
    current = make_predictions([float("nan")] * 5)

    with pytest.raises(PredictionDriftMonitoringError):
        engine.analyze(baseline, current)


def test_boolean_probability_is_rejected(engine):
    baseline = make_predictions([0.50] * 10)
    current = make_predictions([True] * 5)

    with pytest.raises(PredictionDriftMonitoringError):
        engine.analyze(baseline, current)


def test_missing_model_name_is_rejected(engine):
    baseline = [
        {
            "market": "1X2",
            "outcome": "HOME",
            "probability": 0.50,
        }
    ]

    with pytest.raises(PredictionDriftMonitoringError):
        engine.analyze(baseline, [])


def test_blank_market_is_rejected(engine):
    baseline = make_predictions([0.50] * 10, market=" ")

    with pytest.raises(PredictionDriftMonitoringError):
        engine.analyze(baseline, [])


def test_non_list_baseline_is_rejected(engine):
    with pytest.raises(PredictionDriftMonitoringError):
        engine.analyze("invalid", [])


def test_non_list_current_predictions_is_rejected(engine):
    with pytest.raises(PredictionDriftMonitoringError):
        engine.analyze([], "invalid")


def test_invalid_minimum_baseline_sample_is_rejected():
    with pytest.raises(PredictionDriftMonitoringError):
        PredictionDriftMonitoringEngine(
            minimum_baseline_predictions=1
        )


def test_invalid_minimum_current_sample_is_rejected():
    with pytest.raises(PredictionDriftMonitoringError):
        PredictionDriftMonitoringEngine(
            minimum_current_predictions=1
        )


def test_warning_threshold_cannot_exceed_high_threshold():
    with pytest.raises(PredictionDriftMonitoringError):
        PredictionDriftMonitoringEngine(
            warning_mean_shift=0.15,
            high_mean_shift=0.10,
        )


def test_invalid_psi_threshold_order_is_rejected():
    with pytest.raises(PredictionDriftMonitoringError):
        PredictionDriftMonitoringEngine(
            warning_psi=0.30,
            high_psi=0.20,
        )


def test_invalid_bin_count_is_rejected():
    with pytest.raises(PredictionDriftMonitoringError):
        PredictionDriftMonitoringEngine(
            number_of_bins=1
        )


def test_invalid_probability_epsilon_is_rejected():
    with pytest.raises(PredictionDriftMonitoringError):
        PredictionDriftMonitoringEngine(
            probability_epsilon=0.5
        )


def test_summary_counts_all_drift_categories(engine):
    baseline = (
        make_predictions(
            [0.50] * 10,
            market="STABLE",
        )
        + make_predictions(
            [0.50] * 10,
            market="WARNING",
        )
        + make_predictions(
            [0.40] * 10,
            market="HIGH",
        )
        + make_predictions(
            [0.50] * 5,
            market="INSUFFICIENT",
        )
    )

    current = (
        make_predictions(
            [0.50] * 5,
            market="STABLE",
        )
        + make_predictions(
            [0.56] * 5,
            market="WARNING",
        )
        + make_predictions(
            [0.60] * 5,
            market="HIGH",
        )
        + make_predictions(
            [0.50] * 5,
            market="INSUFFICIENT",
        )
    )

    result = engine.analyze(baseline, current)

    assert result.comparison_count == 4
    assert result.stable_count == 1
    assert result.warning_count == 1
    assert result.high_drift_count == 1
    assert result.insufficient_count == 1
    assert result.overall_status == "HIGH_DRIFT"


def test_identical_values_have_zero_standard_deviation(engine):
    baseline = make_predictions([0.50] * 10)
    current = make_predictions([0.50] * 5)

    item = engine.analyze(baseline, current).results[0]

    assert item.baseline_standard_deviation == pytest.approx(0)
    assert item.current_standard_deviation == pytest.approx(0)


def test_standard_deviation_is_population_standard_deviation(engine):
    baseline = make_predictions([0.40, 0.60] * 5)
    current = make_predictions([0.40, 0.60, 0.40, 0.60, 0.40])

    item = engine.analyze(baseline, current).results[0]

    assert item.baseline_standard_deviation == pytest.approx(0.10)
