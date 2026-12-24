
from datetime import datetime, timedelta, timezone

import pytest

from python.prediction.prediction_history_engine import (
    PredictionHistoryEngine,
    PredictionHistoryError,
)


@pytest.fixture
def engine(tmp_path):
    return PredictionHistoryEngine(
        str(tmp_path / "football_history.db")
    )


@pytest.fixture
def fixture_times():
    now = datetime.now(timezone.utc)

    return {
        "prediction_at": now.isoformat(),
        "fixture_date": (now + timedelta(hours=3)).isoformat(),
        "completed_at": (now + timedelta(hours=5)).isoformat(),
    }


@pytest.fixture
def prediction():
    return {
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "home_win_probability": 0.60,
        "draw_probability": 0.25,
        "away_win_probability": 0.15,
    }


def record_sample(
    engine,
    fixture_times,
    prediction,
    **overrides,
):
    arguments = {
        "fixture_date": fixture_times["fixture_date"],
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "model_name": "poisson",
        "model_version": "1.0",
        "prediction": prediction,
        "prediction_at": fixture_times["prediction_at"],
        "league": "Premier League",
        "fixture_id": "fixture-001",
        "market_probabilities": {
            "1x2": {
                "home": 0.60,
                "draw": 0.25,
                "away": 0.15,
            },
            "btts": {
                "yes": 0.55,
                "no": 0.45,
            },
        },
    }

    arguments.update(overrides)

    return engine.record_prediction(**arguments)


def test_database_tables_are_created(engine):
    counts = engine.get_record_counts()

    assert counts == {
        "prediction_history": 0,
        "prediction_market_history": 0,
        "prediction_outcomes": 0,
    }


def test_record_prediction_returns_id(
    engine,
    fixture_times,
    prediction,
):
    prediction_id = record_sample(
        engine,
        fixture_times,
        prediction,
    )

    assert isinstance(prediction_id, str)
    assert len(prediction_id) == 36


def test_record_prediction_stores_prediction(
    engine,
    fixture_times,
    prediction,
):
    prediction_id = record_sample(
        engine,
        fixture_times,
        prediction,
    )

    stored = engine.get_prediction(prediction_id)

    assert stored is not None
    assert stored["home_team"] == "Arsenal"
    assert stored["away_team"] == "Chelsea"
    assert stored["prediction"]["home_win_probability"] == 0.60
    assert stored["actual_outcome"] is None


def test_record_prediction_stores_market_probabilities(
    engine,
    fixture_times,
    prediction,
):
    prediction_id = record_sample(
        engine,
        fixture_times,
        prediction,
    )

    stored = engine.get_prediction(prediction_id)

    assert stored["market_probabilities"]["1x2"]["home"] == 0.60
    assert stored["market_probabilities"]["btts"]["yes"] == 0.55


def test_prediction_counts(
    engine,
    fixture_times,
    prediction,
):
    record_sample(engine, fixture_times, prediction)

    counts = engine.get_record_counts()

    assert counts["prediction_history"] == 1
    assert counts["prediction_market_history"] == 5
    assert counts["prediction_outcomes"] == 0


def test_prediction_must_precede_fixture(
    engine,
    fixture_times,
    prediction,
):
    with pytest.raises(PredictionHistoryError):
        record_sample(
            engine,
            fixture_times,
            prediction,
            prediction_at=fixture_times["fixture_date"],
        )


def test_prediction_cannot_be_after_fixture(
    engine,
    fixture_times,
    prediction,
):
    later = (
        datetime.fromisoformat(fixture_times["fixture_date"])
        + timedelta(minutes=1)
    ).isoformat()

    with pytest.raises(PredictionHistoryError):
        record_sample(
            engine,
            fixture_times,
            prediction,
            prediction_at=later,
        )


def test_prediction_requires_valid_teams(
    engine,
    fixture_times,
    prediction,
):
    with pytest.raises(PredictionHistoryError):
        record_sample(
            engine,
            fixture_times,
            prediction,
            home_team="",
        )


def test_prediction_rejects_same_team(
    engine,
    fixture_times,
    prediction,
):
    with pytest.raises(PredictionHistoryError):
        record_sample(
            engine,
            fixture_times,
            prediction,
            away_team="Arsenal",
        )


def test_prediction_team_must_match_summary(
    engine,
    fixture_times,
    prediction,
):
    wrong_prediction = {
        **prediction,
        "home_team": "Liverpool",
    }

    with pytest.raises(PredictionHistoryError):
        record_sample(
            engine,
            fixture_times,
            wrong_prediction,
        )


def test_invalid_market_probability_is_rejected(
    engine,
    fixture_times,
    prediction,
):
    with pytest.raises(PredictionHistoryError):
        record_sample(
            engine,
            fixture_times,
            prediction,
            market_probabilities={
                "1x2": {
                    "home": 1.5,
                }
            },
        )


def test_duplicate_prediction_is_rejected(
    engine,
    fixture_times,
    prediction,
):
    record_sample(engine, fixture_times, prediction)

    with pytest.raises(PredictionHistoryError):
        record_sample(engine, fixture_times, prediction)


def test_outcome_can_be_recorded(
    engine,
    fixture_times,
    prediction,
):
    prediction_id = record_sample(
        engine,
        fixture_times,
        prediction,
    )

    engine.record_outcome(
        prediction_id=prediction_id,
        home_goals=2,
        away_goals=1,
        completed_at=fixture_times["completed_at"],
        market_outcomes={
            "1x2": {
                "home": 1,
                "draw": 0,
                "away": 0,
            }
        },
    )

    stored = engine.get_prediction(prediction_id)

    assert stored["actual_outcome"]["home_goals"] == 2
    assert stored["actual_outcome"]["away_goals"] == 1
    assert stored["actual_outcome"]["market_outcomes"]["1x2"]["home"] == 1


def test_outcome_cannot_be_recorded_twice(
    engine,
    fixture_times,
    prediction,
):
    prediction_id = record_sample(
        engine,
        fixture_times,
        prediction,
    )

    engine.record_outcome(
        prediction_id,
        2,
        1,
        fixture_times["completed_at"],
    )

    with pytest.raises(PredictionHistoryError):
        engine.record_outcome(
            prediction_id,
            1,
            1,
            fixture_times["completed_at"],
        )


def test_outcome_requires_existing_prediction(
    engine,
    fixture_times,
):
    with pytest.raises(PredictionHistoryError):
        engine.record_outcome(
            "missing-prediction",
            2,
            1,
            fixture_times["completed_at"],
        )


def test_outcome_cannot_precede_fixture_start(
    engine,
    fixture_times,
    prediction,
):
    prediction_id = record_sample(
        engine,
        fixture_times,
        prediction,
    )

    with pytest.raises(PredictionHistoryError):
        engine.record_outcome(
            prediction_id,
            2,
            1,
            fixture_times["prediction_at"],
        )


def test_negative_goals_are_rejected(
    engine,
    fixture_times,
    prediction,
):
    prediction_id = record_sample(
        engine,
        fixture_times,
        prediction,
    )

    with pytest.raises(PredictionHistoryError):
        engine.record_outcome(
            prediction_id,
            -1,
            1,
            fixture_times["completed_at"],
        )


def test_invalid_market_outcome_is_rejected(
    engine,
    fixture_times,
    prediction,
):
    prediction_id = record_sample(
        engine,
        fixture_times,
        prediction,
    )

    with pytest.raises(PredictionHistoryError):
        engine.record_outcome(
            prediction_id,
            2,
            1,
            fixture_times["completed_at"],
            market_outcomes={
                "btts": {
                    "yes": 2,
                }
            },
        )


def test_get_predictions_returns_chronological_records(
    engine,
    fixture_times,
    prediction,
):
    first_id = record_sample(
        engine,
        fixture_times,
        prediction,
    )

    later_prediction_at = (
        datetime.fromisoformat(fixture_times["prediction_at"])
        + timedelta(minutes=10)
    ).isoformat()

    later_fixture_date = (
        datetime.fromisoformat(fixture_times["fixture_date"])
        + timedelta(minutes=10)
    ).isoformat()

    second_id = record_sample(
        engine,
        fixture_times,
        prediction,
        prediction_at=later_prediction_at,
        fixture_date=later_fixture_date,
    )

    records = engine.get_predictions()

    assert len(records) == 2
    assert records[0]["prediction_id"] == first_id
    assert records[1]["prediction_id"] == second_id


def test_get_predictions_filters_by_model(
    engine,
    fixture_times,
    prediction,
):
    record_sample(engine, fixture_times, prediction)

    records = engine.get_predictions(
        model_name="poisson"
    )

    assert len(records) == 1

    assert engine.get_predictions(
        model_name="dixon_coles"
    ) == []


def test_get_predictions_filters_by_prediction_time(
    engine,
    fixture_times,
    prediction,
):
    record_sample(engine, fixture_times, prediction)

    cutoff = (
        datetime.fromisoformat(fixture_times["prediction_at"])
        + timedelta(minutes=1)
    ).isoformat()

    records = engine.get_predictions(
        as_of_date=cutoff,
    )

    assert len(records) == 1


def test_settled_only_filter(
    engine,
    fixture_times,
    prediction,
):
    prediction_id = record_sample(
        engine,
        fixture_times,
        prediction,
    )

    assert engine.get_predictions(settled_only=True) == []

    engine.record_outcome(
        prediction_id,
        2,
        1,
        fixture_times["completed_at"],
    )

    assert len(
        engine.get_predictions(settled_only=True)
    ) == 1


def test_prediction_history_uses_existing_database(
    tmp_path,
):
    from python.data_storage.data_storage_engine import (
        DataStorageEngine,
    )

    database_path = tmp_path / "shared.db"

    storage = DataStorageEngine(str(database_path))
    history = PredictionHistoryEngine(str(database_path))

    counts = storage.get_record_counts()
    prediction_counts = history.get_record_counts()

    assert counts["historical_matches"] == 0
    assert prediction_counts["prediction_history"] == 0


def test_result_object_with_summary_method_is_supported(
    engine,
    fixture_times,
):
    class ExamplePrediction:
        def summary(self):
            return {
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_win_probability": 0.60,
            }

    prediction_id = record_sample(
        engine,
        fixture_times,
        ExamplePrediction(),
    )

    assert engine.get_prediction(prediction_id) is not None


def test_missing_prediction_returns_none(engine):
    assert engine.get_prediction("unknown-id") is None
