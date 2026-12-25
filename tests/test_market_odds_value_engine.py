
import pytest

from python.prediction.market_odds_value_engine import (
    MarketOddsValueEngine,
    MarketOddsValueError,
)


@pytest.fixture
def engine():
    return MarketOddsValueEngine()


@pytest.fixture
def bookmaker_odds():
    return {
        "1X2": {
            "home": 2.00,
            "draw": 3.50,
            "away": 4.00,
        }
    }


@pytest.fixture
def model_probabilities():
    return {
        "1X2": {
            "home": 0.55,
            "draw": 0.25,
            "away": 0.20,
        }
    }


def test_calculates_raw_implied_probabilities(
    engine, bookmaker_odds, model_probabilities
):
    result = engine.analyze(bookmaker_odds, model_probabilities)

    home = result.assessments["1X2"]["home"]

    assert home.raw_implied_probability == pytest.approx(0.50)
    assert home.decimal_odds == pytest.approx(2.00)


def test_calculates_market_overround(
    engine, bookmaker_odds, model_probabilities
):
    result = engine.analyze(bookmaker_odds, model_probabilities)

    expected = (1 / 2.00) + (1 / 3.50) + (1 / 4.00) - 1

    assert result.market_overrounds["1X2"] == pytest.approx(
        expected
    )


def test_adjusted_implied_probabilities_sum_to_one(
    engine, bookmaker_odds, model_probabilities
):
    result = engine.analyze(bookmaker_odds, model_probabilities)

    assessments = result.assessments["1X2"]

    total = sum(
        item.adjusted_implied_probability
        for item in assessments.values()
    )

    assert total == pytest.approx(1.0)


def test_calculates_probability_edge(
    engine, bookmaker_odds, model_probabilities
):
    result = engine.analyze(bookmaker_odds, model_probabilities)

    home = result.assessments["1X2"]["home"]

    expected_adjusted = 0.50 / (
        0.50 + (1 / 3.50) + (1 / 4.00)
    )

    assert home.probability_edge == pytest.approx(
        0.55 - expected_adjusted
    )


def test_calculates_expected_value(
    engine, bookmaker_odds, model_probabilities
):
    result = engine.analyze(bookmaker_odds, model_probabilities)

    home = result.assessments["1X2"]["home"]

    assert home.expected_value == pytest.approx(0.10)


def test_identifies_positive_value(
    engine, bookmaker_odds, model_probabilities
):
    result = engine.analyze(bookmaker_odds, model_probabilities)

    assert (
        result.assessments["1X2"]["home"].value_status
        == "positive"
    )


def test_identifies_negative_value(
    engine, bookmaker_odds
):
    probabilities = {
        "1X2": {
            "home": 0.30,
            "draw": 0.30,
            "away": 0.40,
        }
    }

    result = engine.analyze(bookmaker_odds, probabilities)

    assert (
        result.assessments["1X2"]["home"].value_status
        == "negative"
    )


def test_rejects_missing_market(engine, bookmaker_odds):
    with pytest.raises(MarketOddsValueError):
        engine.analyze(bookmaker_odds, {})


def test_rejects_mismatched_market_names(engine):
    with pytest.raises(MarketOddsValueError):
        engine.analyze(
            {"1X2": {"home": 2.0}},
            {"BTTS": {"home": 0.5}},
        )


def test_rejects_mismatched_outcomes(engine):
    with pytest.raises(MarketOddsValueError):
        engine.analyze(
            {"1X2": {"home": 2.0, "away": 3.0}},
            {"1X2": {"home": 0.5, "draw": 0.5}},
        )


@pytest.mark.parametrize("invalid_odds", [1.0, 0.0, -2.0, float("inf"), float("nan")])
def test_rejects_invalid_decimal_odds(engine, invalid_odds):
    with pytest.raises(MarketOddsValueError):
        engine.analyze(
            {"1X2": {"home": invalid_odds}},
            {"1X2": {"home": 1.0}},
        )


@pytest.mark.parametrize("invalid_probability", [-0.1, 1.1, float("inf"), float("nan")])
def test_rejects_invalid_probabilities(engine, invalid_probability):
    with pytest.raises(MarketOddsValueError):
        engine.analyze(
            {"1X2": {"home": 2.0}},
            {"1X2": {"home": invalid_probability}},
        )


def test_rejects_probabilities_that_do_not_sum_to_one(engine):
    with pytest.raises(MarketOddsValueError):
        engine.analyze(
            {"1X2": {"home": 2.0, "away": 2.0}},
            {"1X2": {"home": 0.60, "away": 0.30}},
        )


def test_supports_multiple_markets(engine):
    odds = {
        "1X2": {
            "home": 2.0,
            "draw": 3.5,
            "away": 4.0,
        },
        "BTTS": {
            "yes": 1.8,
            "no": 2.0,
        },
    }

    probabilities = {
        "1X2": {
            "home": 0.55,
            "draw": 0.25,
            "away": 0.20,
        },
        "BTTS": {
            "yes": 0.60,
            "no": 0.40,
        },
    }

    result = engine.analyze(odds, probabilities)

    assert set(result.assessments) == {"1X2", "BTTS"}
    assert result.assessments["BTTS"]["yes"].expected_value == pytest.approx(
        0.08
    )


def test_summary_is_serializable(
    engine, bookmaker_odds, model_probabilities
):
    result = engine.analyze(bookmaker_odds, model_probabilities)

    summary = result.summary()

    assert "assessments" in summary
    assert "market_overrounds" in summary
    assert isinstance(summary["assessments"]["1X2"]["home"], dict)


def test_constructor_rejects_negative_thresholds():
    with pytest.raises(MarketOddsValueError):
        MarketOddsValueEngine(minimum_expected_value=-0.01)

    with pytest.raises(MarketOddsValueError):
        MarketOddsValueEngine(minimum_probability_edge=-0.01)
