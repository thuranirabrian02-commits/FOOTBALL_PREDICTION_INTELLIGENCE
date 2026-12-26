
import math

import pytest

from python.prediction.model_performance_degradation_engine import (
    ModelPerformanceDegradationEngine,
    ModelPerformanceDegradationError,
    ModelPerformanceDegradationResult,
    ModelPerformanceDegradationSummary,
    ModelPerformanceMetrics,
    PredictionPerformanceObservation,
)


@pytest.fixture
def engine():
    return ModelPerformanceDegradationEngine(
        minimum_baseline_predictions=3,
        minimum_current_predictions=2,
    )


def observations(probabilities, actuals=None, *, model="model_a",
                 market="1X2", outcome="home_win"):
    if actuals is None:
        actuals = [1] * len(probabilities)

    return [
        PredictionPerformanceObservation(
            model_name=model,
            market=market,
            outcome=outcome,
            predicted_probability=probability,
            actual_result=actual,
        )
        for probability, actual in zip(probabilities, actuals)
    ]


def test_stable_performance(engine):
    baseline = observations([0.90, 0.90, 0.90])
    current = observations([0.90, 0.90])

    result = engine.analyze(baseline, current)

    assert result.overall_status == "STABLE"
    assert result.stable_count == 1
    assert result.warning_count == 0
    assert result.high_degradation_count == 0


def test_warning_when_brier_and_log_loss_deteriorate(engine):
    baseline = observations([0.90, 0.90, 0.90])
    current = observations([0.85, 0.85])

    result = engine.analyze(baseline, current)

    item = result.results[0]
    assert item.degradation_status == "WARNING"
    assert item.brier_score_increase == pytest.approx(0.0125)
    assert item.log_loss_increase > 0
    assert result.warning_count == 1


def test_high_degradation_is_detected(engine):
    baseline = observations([0.90, 0.90, 0.90])
    current = observations([0.60, 0.60])

    result = engine.analyze(baseline, current)

    assert result.overall_status == "HIGH_DEGRADATION"
    assert result.high_degradation_count == 1


def test_accuracy_drop_can_trigger_high_degradation(engine):
    baseline = observations([0.90, 0.90, 0.90])
    current = observations([0.40, 0.40])

    result = engine.analyze(baseline, current)

    assert result.results[0].accuracy_drop == pytest.approx(1.0)
    assert result.results[0].degradation_status == "HIGH_DEGRADATION"


def test_improved_performance_is_stable(engine):
    baseline = observations([0.70, 0.70, 0.70])
    current = observations([0.90, 0.90])

    result = engine.analyze(baseline, current)

    assert result.results[0].brier_score_increase < 0
    assert result.results[0].log_loss_increase < 0
    assert result.results[0].degradation_status == "STABLE"


def test_insufficient_baseline_sample(engine):
    baseline = observations([0.90, 0.90])
    current = observations([0.90, 0.90])

    result = engine.analyze(baseline, current)

    assert result.overall_status == "INSUFFICIENT_DATA"
    assert result.insufficient_count == 1
    assert result.results[0].brier_score_increase is None


def test_insufficient_current_sample(engine):
    baseline = observations([0.90, 0.90, 0.90])
    current = observations([0.90])

    result = engine.analyze(baseline, current)

    assert result.results[0].degradation_status == "INSUFFICIENT_DATA"


def test_missing_current_group_is_reported(engine):
    baseline = observations(
        [0.90, 0.90, 0.90],
        outcome="home_win",
    )

    result = engine.analyze(baseline, [])

    assert result.comparison_count == 1
    assert result.results[0].degradation_status == "INSUFFICIENT_DATA"
    assert result.results[0].current_metrics is None


def test_missing_baseline_group_is_reported(engine):
    current = observations([0.90, 0.90])

    result = engine.analyze([], current)

    assert result.results[0].degradation_status == "INSUFFICIENT_DATA"
    assert result.results[0].baseline_metrics is None


def test_groups_are_separated_by_model(engine):
    baseline = (
        observations([0.90, 0.90, 0.90], model="model_a")
        + observations([0.90, 0.90, 0.90], model="model_b")
    )
    current = (
        observations([0.90, 0.90], model="model_a")
        + observations([0.60, 0.60], model="model_b")
    )

    result = engine.analyze(baseline, current)

    statuses = {
        item.model_name: item.degradation_status
        for item in result.results
    }
    assert statuses["model_a"] == "STABLE"
    assert statuses["model_b"] == "HIGH_DEGRADATION"


def test_groups_are_separated_by_market(engine):
    baseline = (
        observations([0.90, 0.90, 0.90], market="1X2")
        + observations([0.90, 0.90, 0.90], market="Over 2.5")
    )
    current = (
        observations([0.90, 0.90], market="1X2")
        + observations([0.60, 0.60], market="Over 2.5")
    )

    result = engine.analyze(baseline, current)

    statuses = {
        item.market: item.degradation_status for item in result.results
    }
    assert statuses["1X2"] == "STABLE"
    assert statuses["Over 2.5"] == "HIGH_DEGRADATION"


def test_groups_are_separated_by_outcome(engine):
    baseline = (
        observations([0.90, 0.90, 0.90], outcome="home_win")
        + observations([0.90, 0.90, 0.90], outcome="away_win")
    )
    current = (
        observations([0.90, 0.90], outcome="home_win")
        + observations([0.85, 0.85], outcome="away_win")
    )

    result = engine.analyze(baseline, current)

    statuses = {
        item.outcome: item.degradation_status for item in result.results
    }
    assert statuses["home_win"] == "STABLE"
    assert statuses["away_win"] == "WARNING"


def test_metrics_are_calculated_correctly(engine):
    baseline = observations(
        [0.80, 0.40, 0.70],
        actuals=[1, 0, 1],
    )

    result = engine.analyze(baseline, baseline)

    metrics = result.results[0].baseline_metrics
    assert metrics.prediction_count == 3
    assert metrics.brier_score == pytest.approx(
        ((0.8 - 1) ** 2 + (0.4 - 0) ** 2 + (0.7 - 1) ** 2) / 3
    )
    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.log_loss == pytest.approx(
        (-math.log(0.8) - math.log(0.6) - math.log(0.7)) / 3
    )


def test_actual_zero_predictions_are_scored_correctly(engine):
    baseline = observations(
        [0.10, 0.20, 0.30],
        actuals=[0, 0, 0],
    )
    current = observations(
        [0.10, 0.20],
        actuals=[0, 0],
    )

    result = engine.analyze(baseline, current)

    assert result.results[0].baseline_metrics.accuracy == 1.0
    assert result.results[0].degradation_status == "STABLE"


def test_probability_zero_and_one_are_supported(engine):
    baseline = observations(
        [0.0, 1.0, 0.0],
        actuals=[0, 1, 0],
    )
    current = observations(
        [0.0, 1.0],
        actuals=[0, 1],
    )

    result = engine.analyze(baseline, current)

    assert result.results[0].baseline_metrics.brier_score == 0.0
    assert math.isfinite(result.results[0].baseline_metrics.log_loss)


def test_empty_inputs_return_no_comparisons(engine):
    result = engine.analyze([], [])

    assert result.comparison_count == 0
    assert result.overall_status == "NO_COMPARISONS"
    assert result.results == ()


def test_summary_counts_multiple_statuses(engine):
    baseline = (
        observations([0.90] * 3, outcome="stable")
        + observations([0.90] * 3, outcome="warning")
        + observations([0.90] * 3, outcome="high")
        + observations([0.90] * 2, outcome="insufficient")
    )
    current = (
        observations([0.90] * 2, outcome="stable")
        + observations([0.85] * 2, outcome="warning")
        + observations([0.60] * 2, outcome="high")
        + observations([0.90], outcome="insufficient")
    )

    result = engine.analyze(baseline, current)

    assert result.comparison_count == 4
    assert result.stable_count == 1
    assert result.warning_count == 1
    assert result.high_degradation_count == 1
    assert result.insufficient_count == 1
    assert result.overall_status == "HIGH_DEGRADATION"


@pytest.mark.parametrize("probability", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_probabilities_are_rejected(engine, probability):
    baseline = observations([0.90, 0.90, 0.90])
    current = observations([probability, 0.90])

    with pytest.raises(ModelPerformanceDegradationError):
        engine.analyze(baseline, current)


@pytest.mark.parametrize("actual", [2, -1, 0.5, float("nan"), "1", None])
def test_invalid_actual_results_are_rejected(engine, actual):
    baseline = observations([0.90, 0.90, 0.90])
    current = observations([0.90, 0.90], actuals=[actual, 1])

    with pytest.raises(ModelPerformanceDegradationError):
        engine.analyze(baseline, current)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", ""),
        ("market", " "),
        ("outcome", None),
    ],
)
def test_invalid_group_fields_are_rejected(engine, field, value):
    record = {
        "model_name": "model_a",
        "market": "1X2",
        "outcome": "home_win",
        "predicted_probability": 0.90,
        "actual_result": 1,
    }
    record[field] = value

    with pytest.raises(ModelPerformanceDegradationError):
        engine.analyze([record], [])


def test_dictionary_observations_are_supported(engine):
    baseline = [
        {
            "model_name": "model_a",
            "market": "1X2",
            "outcome": "home_win",
            "predicted_probability": 0.90,
            "actual_result": 1,
        }
        for _ in range(3)
    ]
    current = [
        {
            "model_name": "model_a",
            "market": "1X2",
            "outcome": "home_win",
            "predicted_probability": 0.90,
            "actual_result": 1,
        }
        for _ in range(2)
    ]

    result = engine.analyze(baseline, current)

    assert result.overall_status == "STABLE"


def test_non_list_input_is_rejected(engine):
    with pytest.raises(ModelPerformanceDegradationError):
        engine.analyze((), [])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum_baseline_predictions": 0},
        {"minimum_current_predictions": 0},
        {"minimum_baseline_predictions": True},
        {"warning_brier_increase": -0.1},
        {"warning_brier_increase": 0.1, "high_brier_increase": 0.1},
        {"warning_log_loss_increase": -0.1},
        {"warning_accuracy_drop": 0.2, "high_accuracy_drop": 0.1},
        {"probability_epsilon": 0},
        {"probability_epsilon": 0.5},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ModelPerformanceDegradationError):
        ModelPerformanceDegradationEngine(**kwargs)


def test_accuracy_threshold_can_be_customised():
    custom_engine = ModelPerformanceDegradationEngine(
        minimum_baseline_predictions=3,
        minimum_current_predictions=2,
        warning_accuracy_drop=0.20,
        high_accuracy_drop=0.30,
    )
    baseline = observations([0.90, 0.90, 0.90])
    current = observations([0.40, 0.40])

    result = custom_engine.analyze(baseline, current)

    assert result.results[0].degradation_status == "HIGH_DEGRADATION"


def test_output_dataclasses_are_returned(engine):
    baseline = observations([0.90, 0.90, 0.90])
    current = observations([0.90, 0.90])

    result = engine.analyze(baseline, current)

    assert isinstance(result, ModelPerformanceDegradationSummary)
    assert isinstance(result.results[0], ModelPerformanceDegradationResult)
    assert isinstance(result.results[0].baseline_metrics, ModelPerformanceMetrics)


def test_overall_status_is_partially_evaluated_when_some_groups_are_insufficient(engine):
    baseline = (
        observations([0.90, 0.90, 0.90], outcome="enough")
        + observations([0.90, 0.90], outcome="too_few")
    )
    current = (
        observations([0.90, 0.90], outcome="enough")
        + observations([0.90], outcome="too_few")
    )

    result = engine.analyze(baseline, current)

    assert result.stable_count == 1
    assert result.insufficient_count == 1
    assert result.overall_status == "PARTIALLY_EVALUATED"
