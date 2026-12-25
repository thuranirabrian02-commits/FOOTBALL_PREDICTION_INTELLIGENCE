
import pytest

from python.prediction.accumulator_evaluation_engine import (
    AccumulatorEvaluationEngine,
    AccumulatorEvaluationError,
)


@pytest.fixture
def engine():
    return AccumulatorEvaluationEngine()


@pytest.fixture
def legs():
    return [
        {
            "market": "1X2",
            "outcome": "home",
            "decimal_odds": 1.60,
            "model_probability": 0.70,
        },
        {
            "market": "Over 1.5",
            "outcome": "over",
            "decimal_odds": 1.80,
            "model_probability": 0.65,
        },
    ]


def test_calculates_combined_odds(engine, legs):
    result = engine.analyze(legs, joint_probability=0.50)

    assert result.combined_odds == pytest.approx(2.88)


def test_uses_supplied_joint_probability(engine, legs):
    result = engine.analyze(legs, joint_probability=0.40)

    assert result.joint_probability == pytest.approx(0.40)


def test_does_not_assume_independence(engine, legs):
    result = engine.analyze(legs, joint_probability=0.40)

    assert result.independent_probability_estimate == pytest.approx(
        0.70 * 0.65
    )
    assert result.joint_probability != pytest.approx(
        result.independent_probability_estimate
    )


def test_calculates_positive_correlation_status(engine, legs):
    result = engine.analyze(legs, joint_probability=0.50)

    assert result.correlation_status == "positive"


def test_calculates_negative_correlation_status(engine, legs):
    result = engine.analyze(legs, joint_probability=0.30)

    assert result.correlation_status == "negative"


def test_identifies_approximately_independent_legs(engine, legs):
    result = engine.analyze(legs, joint_probability=0.455)

    assert result.correlation_status == "approximately_independent"


def test_calculates_correlation_adjustment(engine, legs):
    result = engine.analyze(legs, joint_probability=0.50)

    assert result.correlation_adjustment == pytest.approx(
        0.50 / (0.70 * 0.65)
    )


def test_calculates_expected_value(engine, legs):
    result = engine.analyze(legs, joint_probability=0.40)

    assert result.expected_value == pytest.approx(0.152)


def test_calculates_expected_return(engine, legs):
    result = engine.analyze(legs, joint_probability=0.40)

    assert result.expected_return_per_unit == pytest.approx(1.152)


def test_identifies_target_odds(engine, legs):
    result = engine.analyze(legs, joint_probability=0.40)

    assert result.meets_target_odds is True


def test_identifies_odds_below_target(engine, legs):
    low_odds_legs = [
        {
            "market": "1X2",
            "outcome": "home",
            "decimal_odds": 1.20,
            "model_probability": 0.80,
        },
        {
            "market": "BTTS",
            "outcome": "no",
            "decimal_odds": 1.50,
            "model_probability": 0.70,
        },
    ]

    result = engine.analyze(
        low_odds_legs,
        joint_probability=0.55,
    )

    assert result.meets_target_odds is False


def test_identifies_negative_value(engine, legs):
    result = engine.analyze(legs, joint_probability=0.20)

    assert result.value_status == "negative"


def test_identifies_positive_value(engine, legs):
    result = engine.analyze(legs, joint_probability=0.50)

    assert result.value_status == "positive"


def test_rejects_single_leg_accumulator(engine, legs):
    with pytest.raises(AccumulatorEvaluationError):
        engine.analyze(legs[:1], joint_probability=0.50)


def test_rejects_empty_legs(engine):
    with pytest.raises(AccumulatorEvaluationError):
        engine.analyze([], joint_probability=0.50)


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, float("inf"), float("nan")],
)
def test_rejects_invalid_joint_probability(engine, legs, probability):
    with pytest.raises(AccumulatorEvaluationError):
        engine.analyze(legs, joint_probability=probability)


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, float("inf"), float("nan")],
)
def test_rejects_invalid_leg_probability(engine, legs, probability):
    legs[0]["model_probability"] = probability

    with pytest.raises(AccumulatorEvaluationError):
        engine.analyze(legs, joint_probability=0.40)


@pytest.mark.parametrize(
    "odds",
    [1.0, 0.0, -2.0, float("inf"), float("nan")],
)
def test_rejects_invalid_leg_odds(engine, legs, odds):
    legs[0]["decimal_odds"] = odds

    with pytest.raises(AccumulatorEvaluationError):
        engine.analyze(legs, joint_probability=0.40)


def test_rejects_duplicate_selections(engine, legs):
    legs.append(dict(legs[0]))

    with pytest.raises(AccumulatorEvaluationError):
        engine.analyze(legs, joint_probability=0.40)


def test_rejects_joint_probability_above_independent_estimate_when_leg_zero(
    engine, legs
):
    legs[0]["model_probability"] = 0.0

    with pytest.raises(AccumulatorEvaluationError):
        engine.analyze(legs, joint_probability=0.10)


def test_rejects_invalid_configuration():
    with pytest.raises(AccumulatorEvaluationError):
        AccumulatorEvaluationEngine(target_minimum_odds=1.0)

    with pytest.raises(AccumulatorEvaluationError):
        AccumulatorEvaluationEngine(
            target_minimum_odds=3.0,
            target_maximum_odds=2.0,
        )

    with pytest.raises(AccumulatorEvaluationError):
        AccumulatorEvaluationEngine(minimum_expected_value=-0.01)


def test_summary_contains_evaluation_fields(engine, legs):
    result = engine.analyze(legs, joint_probability=0.40)

    summary = result.summary()

    assert summary["combined_odds"] == pytest.approx(2.88)
    assert summary["joint_probability"] == pytest.approx(0.40)
    assert summary["meets_target_odds"] is True
    assert len(summary["legs"]) == 2


def test_does_not_modify_input_legs(engine, legs):
    original = [dict(item) for item in legs]

    engine.analyze(legs, joint_probability=0.40)

    assert legs == original
