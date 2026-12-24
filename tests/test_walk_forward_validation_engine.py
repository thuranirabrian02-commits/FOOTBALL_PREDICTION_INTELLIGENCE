
from __future__ import annotations

from copy import deepcopy
from datetime import date

import pytest

from python.prediction.prediction_backtesting_engine import (
    PredictionBacktestingEngine,
)
from python.prediction.walk_forward_validation_engine import (
    WalkForwardValidationEngine,
    WalkForwardValidationError,
)


class FakePredictionHistory:
    def __init__(self, records=None):
        self.records = records or []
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

        records = deepcopy(self.records)

        if model_name is not None:
            records = [
                record for record in records
                if record.get("model_name") == model_name
            ]

        if settled_only:
            records = [
                record for record in records
                if isinstance(record.get("actual_outcome"), dict)
            ]

        return records


def make_record(
    prediction_id,
    fixture_date,
    model_name="Poisson",
    model_version="1.0",
    probabilities=None,
    outcomes=None,
):
    if probabilities is None:
        probabilities = {
            "btts": {
                "yes": 0.70,
                "no": 0.30,
            }
        }

    if outcomes is None:
        outcomes = {
            "btts": {
                "yes": 1,
                "no": 0,
            }
        }

    return {
        "prediction_id": prediction_id,
        "model_name": model_name,
        "model_version": model_version,
        "prediction_at": f"{fixture_date}T10:00:00+00:00",
        "fixture_date": f"{fixture_date}T15:00:00+00:00",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "market_probabilities": probabilities,
        "actual_outcome": {
            "home_goals": 2,
            "away_goals": 1,
            "completed_at": f"{fixture_date}T17:00:00+00:00",
            "market_outcomes": outcomes,
        },
    }


def make_engine(
    records=None,
    window_days=30,
    step_days=None,
    minimum_samples=1,
):
    history = FakePredictionHistory(records)
    backtester = PredictionBacktestingEngine(history)
    engine = WalkForwardValidationEngine(
        backtester,
        window_days=window_days,
        step_days=step_days,
        minimum_samples=minimum_samples,
    )
    return engine, history


def test_constructor_accepts_valid_backtesting_engine():
    engine, _ = make_engine()
    assert isinstance(engine, WalkForwardValidationEngine)


def test_constructor_rejects_none_backtesting_engine():
    with pytest.raises(WalkForwardValidationError):
        WalkForwardValidationEngine(None)


def test_constructor_rejects_object_without_evaluate():
    with pytest.raises(WalkForwardValidationError):
        WalkForwardValidationEngine(object())


@pytest.mark.parametrize("window_days", [0, -1, 1.5, True])
def test_constructor_rejects_invalid_window_days(window_days):
    _, history = make_engine()

    backtester = PredictionBacktestingEngine(history)

    with pytest.raises(WalkForwardValidationError):
        WalkForwardValidationEngine(
            backtester,
            window_days=window_days,
        )


@pytest.mark.parametrize("step_days", [0, -1, 1.5, True])
def test_constructor_rejects_invalid_step_days(step_days):
    _, history = make_engine()

    backtester = PredictionBacktestingEngine(history)

    with pytest.raises(WalkForwardValidationError):
        WalkForwardValidationEngine(
            backtester,
            step_days=step_days,
        )


@pytest.mark.parametrize("minimum_samples", [0, -1, 1.5, True])
def test_constructor_rejects_invalid_minimum_samples(minimum_samples):
    _, history = make_engine()

    backtester = PredictionBacktestingEngine(history)

    with pytest.raises(WalkForwardValidationError):
        WalkForwardValidationEngine(
            backtester,
            minimum_samples=minimum_samples,
        )


def test_default_step_days_equal_window_days():
    engine, _ = make_engine(window_days=21)

    assert engine.step_days == 21


def test_history_is_retrieved_as_settled_only():
    records = [make_record("p1", "2026-01-01")]
    engine, history = make_engine(records)

    engine.evaluate()

    assert history.last_call["settled_only"] is True


def test_evaluate_creates_one_window_for_short_date_range():
    records = [
        make_record("p1", "2026-01-01"),
        make_record("p2", "2026-01-10"),
    ]

    engine, _ = make_engine(
        records,
        window_days=30,
    )

    result = engine.evaluate()

    assert len(result.windows) == 1
    assert result.windows[0].start_date == date(2026, 1, 1)
    assert result.windows[0].end_date == date(2026, 1, 10)


def test_evaluate_creates_non_overlapping_windows():
    records = [
        make_record("p1", "2026-01-01"),
        make_record("p2", "2026-01-10"),
        make_record("p3", "2026-01-11"),
        make_record("p4", "2026-01-20"),
        make_record("p5", "2026-01-21"),
    ]

    engine, _ = make_engine(
        records,
        window_days=10,
    )

    result = engine.evaluate()

    assert len(result.windows) == 3
    assert result.windows[0].start_date == date(2026, 1, 1)
    assert result.windows[0].end_date == date(2026, 1, 10)
    assert result.windows[1].start_date == date(2026, 1, 11)
    assert result.windows[1].end_date == date(2026, 1, 20)
    assert result.windows[2].start_date == date(2026, 1, 21)
    assert result.windows[2].end_date == date(2026, 1, 21)


def test_evaluate_supports_overlapping_windows():
    records = [
        make_record("p1", "2026-01-01"),
        make_record("p2", "2026-01-10"),
        make_record("p3", "2026-01-15"),
    ]

    engine, _ = make_engine(
        records,
        window_days=10,
        step_days=5,
    )

    result = engine.evaluate()

    assert len(result.windows) == 3
    assert result.windows[0].start_date == date(2026, 1, 1)
    assert result.windows[1].start_date == date(2026, 1, 6)
    assert result.windows[2].start_date == date(2026, 1, 11)


def test_evaluate_includes_final_partial_window():
    records = [
        make_record("p1", "2026-01-01"),
        make_record("p2", "2026-01-31"),
        make_record("p3", "2026-02-01"),
    ]

    engine, _ = make_engine(
        records,
        window_days=30,
    )

    result = engine.evaluate()

    assert result.windows[-1].start_date == date(2026, 1, 31)
    assert result.windows[-1].end_date == date(2026, 2, 1)


def test_evaluate_discovers_multiple_models():
    records = [
        make_record("p1", "2026-01-01", model_name="Poisson"),
        make_record("p2", "2026-01-02", model_name="Dixon-Coles"),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate()

    assert result.model_names == ["Dixon-Coles", "Poisson"]
    assert set(result.windows[0].model_results) == {
        "Dixon-Coles",
        "Poisson",
    }


def test_evaluate_can_select_specific_models():
    records = [
        make_record("p1", "2026-01-01", model_name="Poisson"),
        make_record("p2", "2026-01-02", model_name="Dixon-Coles"),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(model_names=["Poisson"])

    assert result.model_names == ["Poisson"]
    assert set(result.windows[0].model_results) == {"Poisson"}


def test_evaluate_rejects_empty_model_names():
    engine, _ = make_engine([make_record("p1", "2026-01-01")])

    with pytest.raises(WalkForwardValidationError):
        engine.evaluate(model_names=[])


def test_evaluate_rejects_invalid_model_names():
    engine, _ = make_engine([make_record("p1", "2026-01-01")])

    with pytest.raises(WalkForwardValidationError):
        engine.evaluate(model_names=["Poisson", " "])


def test_evaluate_rejects_duplicate_model_names():
    engine, _ = make_engine([make_record("p1", "2026-01-01")])

    with pytest.raises(WalkForwardValidationError):
        engine.evaluate(model_names=["Poisson", "Poisson"])


def test_evaluate_rejects_invalid_start_date():
    engine, _ = make_engine([make_record("p1", "2026-01-01")])

    with pytest.raises(WalkForwardValidationError):
        engine.evaluate(start_date="not-a-date")


def test_evaluate_rejects_invalid_end_date():
    engine, _ = make_engine([make_record("p1", "2026-01-01")])

    with pytest.raises(WalkForwardValidationError):
        engine.evaluate(end_date="not-a-date")


def test_evaluate_rejects_start_date_after_end_date():
    engine, _ = make_engine([make_record("p1", "2026-01-01")])

    with pytest.raises(WalkForwardValidationError):
        engine.evaluate(
            start_date="2026-02-01",
            end_date="2026-01-01",
        )


def test_evaluate_filters_fixture_start_date():
    records = [
        make_record("old", "2025-12-31"),
        make_record("new", "2026-01-01"),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(start_date="2026-01-01")

    assert result.first_fixture_date == date(2026, 1, 1)
    assert result.last_fixture_date == date(2026, 1, 1)


def test_evaluate_filters_fixture_end_date():
    records = [
        make_record("old", "2026-01-01"),
        make_record("new", "2026-02-01"),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(end_date="2026-01-31")

    assert result.first_fixture_date == date(2026, 1, 1)
    assert result.last_fixture_date == date(2026, 1, 1)


def test_evaluate_supports_datetime_fixture_filters():
    records = [
        make_record("p1", "2026-01-01"),
        make_record("p2", "2026-01-02"),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(
        start_date="2026-01-02T00:00:00+00:00",
        end_date="2026-01-02T23:59:59+00:00",
    )

    assert result.first_fixture_date == date(2026, 1, 2)
    assert result.last_fixture_date == date(2026, 1, 2)


def test_evaluate_can_filter_one_market():
    records = [
        make_record(
            "p1",
            "2026-01-01",
            probabilities={
                "btts": {"yes": 0.70, "no": 0.30},
                "1x2": {
                    "home": 0.60,
                    "draw": 0.25,
                    "away": 0.15,
                },
            },
            outcomes={
                "btts": {"yes": 1, "no": 0},
                "1x2": {
                    "home": 1,
                    "draw": 0,
                    "away": 0,
                },
            },
        )
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(market="btts")

    assert list(
        result.windows[0].model_results["Poisson"].markets
    ) == ["btts"]


def test_evaluate_rejects_invalid_market():
    engine, _ = make_engine([make_record("p1", "2026-01-01")])

    with pytest.raises(WalkForwardValidationError):
        engine.evaluate(market=" ")


def test_evaluate_warns_when_sample_count_is_below_minimum():
    records = [
        make_record("p1", "2026-01-01"),
    ]

    engine, _ = make_engine(
        records,
        minimum_samples=5,
    )

    result = engine.evaluate()

    assert any(
        "only 1 samples" in warning
        for warning in result.windows[0].warnings
    )


def test_evaluate_does_not_warn_when_sample_count_meets_minimum():
    records = [
        make_record("p1", "2026-01-01"),
        make_record("p2", "2026-01-02"),
    ]

    engine, _ = make_engine(
        records,
        minimum_samples=2,
    )

    result = engine.evaluate()

    assert not any(
        "only" in warning and "samples" in warning
        for warning in result.windows[0].warnings
    )


def test_evaluate_reports_first_and_last_fixture_dates():
    records = [
        make_record("p1", "2026-01-03"),
        make_record("p2", "2026-02-10"),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate()

    assert result.first_fixture_date == date(2026, 1, 3)
    assert result.last_fixture_date == date(2026, 2, 10)


def test_evaluate_builds_performance_trends():
    records = [
        make_record(
            "p1",
            "2026-01-01",
            probabilities={"btts": {"yes": 0.80, "no": 0.20}},
            outcomes={"btts": {"yes": 1, "no": 0}},
        ),
        make_record(
            "p2",
            "2026-01-11",
            probabilities={"btts": {"yes": 0.55, "no": 0.45}},
            outcomes={"btts": {"yes": 0, "no": 1}},
        ),
    ]

    engine, _ = make_engine(
        records,
        window_days=10,
    )

    result = engine.evaluate()

    trend = result.performance_trends["Poisson|btts"]

    assert trend.first_window_start == date(2026, 1, 1)
    assert trend.last_window_start == date(2026, 1, 11)
    assert trend.accuracy_change == -1.0
    assert trend.brier_score_change > 0


def test_evaluate_does_not_create_trend_with_only_one_valid_window():
    records = [
        make_record("p1", "2026-01-01"),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate()

    assert result.performance_trends == {}


def test_evaluate_ignores_unsettled_records():
    record = make_record("p1", "2026-01-01")
    record["actual_outcome"] = None

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.windows == []
    assert result.first_fixture_date is None
    assert result.warnings


def test_evaluate_ignores_invalid_fixture_dates():
    record = make_record("p1", "2026-01-01")
    record["fixture_date"] = "invalid-date"

    engine, _ = make_engine([record])
    result = engine.evaluate()

    assert result.windows == []
    assert any(
        "invalid fixture_date" in warning
        for warning in result.warnings
    )


def test_evaluate_returns_empty_result_for_empty_history():
    engine, _ = make_engine()

    result = engine.evaluate()

    assert result.windows == []
    assert result.model_names == []
    assert result.performance_trends == {}
    assert result.first_fixture_date is None
    assert result.last_fixture_date is None


def test_result_reports_configuration():
    engine, _ = make_engine(
        [make_record("p1", "2026-01-01")],
        window_days=14,
        step_days=7,
        minimum_samples=3,
    )

    result = engine.evaluate()

    assert result.window_days == 14
    assert result.step_days == 7
    assert result.minimum_samples == 3


def test_window_numbers_are_sequential():
    records = [
        make_record("p1", "2026-01-01"),
        make_record("p2", "2026-01-11"),
        make_record("p3", "2026-01-21"),
    ]

    engine, _ = make_engine(
        records,
        window_days=10,
    )

    result = engine.evaluate()

    assert [
        window.window_number for window in result.windows
    ] == [1, 2, 3]


def test_model_without_predictions_is_reported():
    records = [
        make_record("p1", "2026-01-01", model_name="Poisson"),
    ]

    engine, _ = make_engine(records)
    result = engine.evaluate(
        model_names=["Poisson", "Dixon-Coles"]
    )

    assert any(
        "Dixon-Coles" in warning
        for warning in result.warnings
    )
