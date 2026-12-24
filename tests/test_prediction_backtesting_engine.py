
from __future__ import annotations

from copy import deepcopy

import pytest

from python.prediction.prediction_backtesting_engine import (
    MarketBacktestMetrics,
    PredictionBacktestingEngine,
    PredictionBacktestingError,
)


class FakePredictionHistory:
    def __init__(self, records):
        self.records = records
        self.last_call = None

    def get_predictions(
        self,
        as_of_date=None,
        model_name=None,
        settled_only=False,
    ):
        self.last_call = {
            "as_of_date": as_of_date,
            "model_name": model_name,
            "settled_only": settled_only,
        }

        records = self.records

        if model_name is not None:
            records = [
                record
                for record in records
                if record.get("model_name") == model_name
            ]

        if settled_only:
            records = [
                record
                for record in records
                if isinstance(record.get("actual_outcome"), dict)
            ]

        return deepcopy(records)


def make_record(
    prediction_id="prediction-1",
    model_name="Poisson",
    model_version="1.0",
    prediction_at="2026-01-01T10:00:00+00:00",
    fixture_date="2026-01-02T15:00:00+00:00",
    probabilities=None,
    outcomes=None,
):
    if probabilities is None:
        probabilities = {
            "1x2": {
                "home": 0.60,
                "draw": 0.25,
                "away": 0.15,
            }
        }

    if outcomes is None:
        outcomes = {
            "1x2": {
                "home": 1,
                "draw": 0,
                "away": 0,
            }
        }

    return {
        "prediction_id": prediction_id,
        "model_name": model_name,
        "model_version": model_version,
        "prediction_at": prediction_at,
        "fixture_date": fixture_date,
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "market_probabilities": probabilities,
        "actual_outcome": {
            "home_goals": 2,
            "away_goals": 1,
            "completed_at": "2026-01-02T17:00:00+00:00",
            "market_outcomes": outcomes,
        },
    }


def make_engine(records=None, **kwargs):
    history = FakePredictionHistory(records or [])
    return PredictionBacktestingEngine(history, **kwargs), history


def test_constructor_accepts_valid_history_engine():
    engine, _ = make_engine()
    assert isinstance(engine, PredictionBacktestingEngine)


def test_constructor_rejects_none_history_engine():
    with pytest.raises(PredictionBacktestingError):
        PredictionBacktestingEngine(None)


def test_constructor_rejects_missing_get_predictions():
    with pytest.raises(PredictionBacktestingError):
        PredictionBacktestingEngine(object())


@pytest.mark.parametrize("bins", [0, -1, 1.5, True])
def test_constructor_rejects_invalid_calibration_bins(bins):
    with pytest.raises(PredictionBacktestingError):
        make_engine(calibration_bins=bins)


@pytest.mark.parametrize(
    "tolerance",
    [0, -1, float("nan"), float("inf"), True],
)
def test_constructor_rejects_invalid_probability_tolerance(tolerance):
    with pytest.raises(PredictionBacktestingError):
        make_engine(probability_tolerance=tolerance)


@pytest.mark.parametrize(
    "epsilon",
    [0, -0.1, 0.5, 1, float("nan"), True],
)
def test_constructor_rejects_invalid_epsilon(epsilon):
    with pytest.raises(PredictionBacktestingError):
        make_engine(epsilon=epsilon)


def test_evaluate_requests_settled_predictions():
    engine, history = make_engine([make_record()])

    engine.evaluate()

    assert history.last_call["settled_only"] is True


def test_evaluate_calculates_market_metrics():
    engine, _ = make_engine([make_record()])

    result = engine.evaluate()

    metrics = result.markets["1x2"]

    assert isinstance(metrics, MarketBacktestMetrics)
    assert metrics.sample_count == 1
    assert metrics.accuracy == 1.0
    assert metrics.correct_predictions == 1
    assert metrics.brier_score == pytest.approx(
        (0.60 - 1) ** 2
        + (0.25 - 0) ** 2
        + (0.15 - 0) ** 2
    )
    assert metrics.log_loss == pytest.approx(-__import__("math").log(0.60))
    assert metrics.average_confidence == pytest.approx(0.60)


def test_evaluate_calculates_expected_calibration_error():
    records = [
        make_record(
            prediction_id="p1",
            probabilities={
                "btts": {"yes": 0.80, "no": 0.20}
            },
            outcomes={
                "btts": {"yes": 1, "no": 0}
            },
        ),
        make_record(
            prediction_id="p2",
            probabilities={
                "btts": {"yes": 0.80, "no": 0.20}
            },
            outcomes={
                "btts": {"yes": 0, "no": 1}
            },
        ),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate()

    metrics = result.markets["btts"]

    assert metrics.sample_count == 2
    assert metrics.accuracy == 0.5
    assert metrics.expected_calibration_error == pytest.approx(0.30)


def test_evaluate_handles_multiple_markets():
    record = make_record(
        probabilities={
            "1x2": {
                "home": 0.60,
                "draw": 0.25,
                "away": 0.15,
            },
            "btts": {
                "yes": 0.70,
                "no": 0.30,
            },
            "over_2_5": {
                "over": 0.65,
                "under": 0.35,
            },
        },
        outcomes={
            "1x2": {
                "home": 1,
                "draw": 0,
                "away": 0,
            },
            "btts": {
                "yes": 1,
                "no": 0,
            },
            "over_2_5": {
                "over": 1,
                "under": 0,
            },
        },
    )

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert set(result.markets) == {
        "1x2",
        "btts",
        "over_2_5",
    }


def test_evaluate_can_filter_one_market():
    record = make_record(
        probabilities={
            "1x2": {
                "home": 0.60,
                "draw": 0.25,
                "away": 0.15,
            },
            "btts": {
                "yes": 0.70,
                "no": 0.30,
            },
        },
        outcomes={
            "1x2": {
                "home": 1,
                "draw": 0,
                "away": 0,
            },
            "btts": {
                "yes": 1,
                "no": 0,
            },
        },
    )

    engine, _ = make_engine([record])
    result = engine.evaluate(market="btts")

    assert list(result.markets) == ["btts"]


def test_evaluate_filters_model_name():
    records = [
        make_record(prediction_id="p1", model_name="Poisson"),
        make_record(prediction_id="p2", model_name="Dixon-Coles"),
    ]

    engine, history = make_engine(records)
    result = engine.evaluate(model_name="Poisson")

    assert history.last_call["model_name"] == "Poisson"
    assert result.model_name == "Poisson"
    assert result.prediction_count == 1


def test_evaluate_filters_model_version():
    records = [
        make_record(prediction_id="p1", model_version="1.0"),
        make_record(prediction_id="p2", model_version="2.0"),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(model_version="2.0")

    assert result.model_version == "2.0"
    assert result.markets["1x2"].sample_count == 1


def test_evaluate_filters_prediction_start():
    records = [
        make_record(
            prediction_id="old",
            prediction_at="2025-12-01T10:00:00+00:00",
        ),
        make_record(
            prediction_id="new",
            prediction_at="2026-01-01T10:00:00+00:00",
        ),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(
        prediction_start="2026-01-01T00:00:00+00:00"
    )

    assert result.markets["1x2"].sample_count == 1


def test_evaluate_filters_prediction_end():
    records = [
        make_record(
            prediction_id="old",
            prediction_at="2025-12-01T10:00:00+00:00",
        ),
        make_record(
            prediction_id="new",
            prediction_at="2026-02-01T10:00:00+00:00",
        ),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(
        prediction_end="2026-01-01T23:59:59+00:00"
    )

    assert result.markets["1x2"].sample_count == 1


def test_evaluate_filters_fixture_start():
    records = [
        make_record(
            prediction_id="old",
            fixture_date="2025-12-20T15:00:00+00:00",
        ),
        make_record(
            prediction_id="new",
            fixture_date="2026-01-02T15:00:00+00:00",
        ),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(
        fixture_start="2026-01-01"
    )

    assert result.markets["1x2"].sample_count == 1


def test_evaluate_filters_fixture_end():
    records = [
        make_record(
            prediction_id="old",
            fixture_date="2025-12-20T15:00:00+00:00",
        ),
        make_record(
            prediction_id="new",
            fixture_date="2026-02-02T15:00:00+00:00",
        ),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(
        fixture_end="2026-01-31"
    )

    assert result.markets["1x2"].sample_count == 1


def test_as_of_date_excludes_predictions_at_or_after_cutoff():
    records = [
        make_record(
            prediction_id="before",
            prediction_at="2025-12-31T23:59:59+00:00",
        ),
        make_record(
            prediction_id="at_cutoff",
            prediction_at="2026-01-01T00:00:00+00:00",
        ),
        make_record(
            prediction_id="after",
            prediction_at="2026-01-02T10:00:00+00:00",
        ),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(as_of_date="2026-01-01T00:00:00+00:00")

    assert result.markets["1x2"].sample_count == 1


def test_evaluate_rejects_invalid_date_range():
    engine, _ = make_engine([make_record()])

    with pytest.raises(PredictionBacktestingError):
        engine.evaluate(
            prediction_start="2026-02-01",
            prediction_end="2026-01-01",
        )


def test_evaluate_rejects_invalid_date_string():
    engine, _ = make_engine([make_record()])

    with pytest.raises(PredictionBacktestingError):
        engine.evaluate(prediction_start="not-a-date")


def test_evaluate_rejects_invalid_model_name():
    engine, _ = make_engine([make_record()])

    with pytest.raises(PredictionBacktestingError):
        engine.evaluate(model_name=" ")


def test_evaluate_rejects_invalid_model_version():
    engine, _ = make_engine([make_record()])

    with pytest.raises(PredictionBacktestingError):
        engine.evaluate(model_version=" ")


def test_evaluate_rejects_invalid_market_name():
    engine, _ = make_engine([make_record()])

    with pytest.raises(PredictionBacktestingError):
        engine.evaluate(market=" ")


def test_invalid_probability_sum_is_skipped():
    record = make_record(
        probabilities={
            "1x2": {
                "home": 0.60,
                "draw": 0.20,
                "away": 0.10,
            }
        }
    )

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.markets == {}
    assert result.skipped_market_count == 1


def test_negative_probability_is_skipped():
    record = make_record(
        probabilities={
            "1x2": {
                "home": -0.10,
                "draw": 0.50,
                "away": 0.60,
            }
        }
    )

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.skipped_market_count == 1


def test_probability_above_one_is_skipped():
    record = make_record(
        probabilities={
            "1x2": {
                "home": 1.10,
                "draw": 0.00,
                "away": -0.10,
            }
        }
    )

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.skipped_market_count == 1


def test_nan_probability_is_skipped():
    record = make_record(
        probabilities={
            "1x2": {
                "home": float("nan"),
                "draw": 0.25,
                "away": 0.75,
            }
        }
    )

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.skipped_market_count == 1


def test_mismatched_selection_keys_are_skipped():
    record = make_record(
        probabilities={
            "1x2": {
                "home": 0.60,
                "draw": 0.25,
                "away": 0.15,
            }
        },
        outcomes={
            "1x2": {
                "home": 1,
                "draw": 0,
            }
        },
    )

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.skipped_market_count == 1


def test_outcomes_must_contain_exactly_one_winner():
    record = make_record(
        outcomes={
            "1x2": {
                "home": 1,
                "draw": 1,
                "away": 0,
            }
        }
    )

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.skipped_market_count == 1


def test_missing_market_outcome_is_counted():
    record = make_record(
        probabilities={
            "1x2": {
                "home": 0.60,
                "draw": 0.25,
                "away": 0.15,
            },
            "btts": {
                "yes": 0.70,
                "no": 0.30,
            },
        },
        outcomes={
            "1x2": {
                "home": 1,
                "draw": 0,
                "away": 0,
            }
        },
    )

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.markets["1x2"].sample_count == 1
    assert result.missing_market_count == 1


def test_requested_market_missing_from_prediction_is_counted():
    engine, _ = make_engine([make_record()])

    result = engine.evaluate(market="btts")

    assert result.markets == {}
    assert result.missing_market_count == 1


def test_unsettled_prediction_is_not_evaluated():
    record = make_record()
    record["actual_outcome"] = None

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.settled_prediction_count == 0
    assert result.markets == {}


def test_invalid_prediction_timestamp_is_skipped():
    record = make_record()
    record["prediction_at"] = "invalid-date"

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.markets == {}
    assert any(
        "invalid prediction_at" in warning
        for warning in result.warnings
    )


def test_invalid_fixture_timestamp_is_skipped():
    record = make_record()
    record["fixture_date"] = "invalid-date"

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.markets == {}
    assert any(
        "invalid fixture_date" in warning
        for warning in result.warnings
    )


def test_empty_history_returns_empty_report():
    engine, _ = make_engine()

    result = engine.evaluate()

    assert result.prediction_count == 0
    assert result.settled_prediction_count == 0
    assert result.evaluated_prediction_count == 0
    assert result.markets == {}
    assert result.warnings


def test_multiple_predictions_are_averaged():
    records = [
        make_record(
            prediction_id="p1",
            probabilities={
                "btts": {"yes": 0.80, "no": 0.20}
            },
            outcomes={
                "btts": {"yes": 1, "no": 0}
            },
        ),
        make_record(
            prediction_id="p2",
            probabilities={
                "btts": {"yes": 0.30, "no": 0.70}
            },
            outcomes={
                "btts": {"yes": 0, "no": 1}
            },
        ),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate()

    metrics = result.markets["btts"]

    assert metrics.sample_count == 2
    assert metrics.correct_predictions == 2
    assert metrics.accuracy == 1.0
    assert metrics.brier_score == pytest.approx(
        (
            (0.80 - 1) ** 2 + (0.20 - 0) ** 2
            + (0.30 - 0) ** 2 + (0.70 - 1) ** 2
        ) / 2
    )


def test_tied_top_probability_can_count_as_correct():
    record = make_record(
        probabilities={
            "three_way": {
                "home": 0.40,
                "draw": 0.40,
                "away": 0.20,
            }
        },
        outcomes={
            "three_way": {
                "home": 0,
                "draw": 1,
                "away": 0,
            }
        },
    )

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.markets["three_way"].accuracy == 1.0


def test_zero_actual_probability_uses_epsilon_clipping():
    record = make_record(
        probabilities={
            "btts": {
                "yes": 0.0,
                "no": 1.0,
            }
        },
        outcomes={
            "btts": {
                "yes": 1,
                "no": 0,
            }
        },
    )

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert math_is_finite(result.markets["btts"].log_loss)
    assert result.markets["btts"].log_loss > 0


def test_result_reports_model_version_when_unambiguous():
    engine, _ = make_engine([
        make_record(model_version="2.1")
    ])

    result = engine.evaluate()

    assert result.model_version == "2.1"


def test_result_model_version_is_none_when_mixed():
    engine, _ = make_engine([
        make_record(prediction_id="p1", model_version="1.0"),
        make_record(prediction_id="p2", model_version="2.0"),
    ])

    result = engine.evaluate()

    assert result.model_version is None


def test_prediction_count_and_settled_count_are_reported():
    settled = make_record(prediction_id="settled")
    unsettled = make_record(prediction_id="unsettled")
    unsettled["actual_outcome"] = None

    engine, _ = make_engine([settled, unsettled])
    result = engine.evaluate()

    # The history provider is asked for settled records only.
    assert result.prediction_count == 1
    assert result.settled_prediction_count == 1


def math_is_finite(value):
    import math
    return math.isfinite(value)
