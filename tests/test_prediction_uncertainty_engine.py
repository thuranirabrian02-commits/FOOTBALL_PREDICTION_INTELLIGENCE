
from types import SimpleNamespace

import pytest

from python.prediction.prediction_uncertainty_engine import (
    PredictionUncertaintyEngine,
    PredictionUncertaintyError,
)


@pytest.fixture
def engine():
    return PredictionUncertaintyEngine(
        minimum_matches=5,
        preferred_matches=20,
        maximum_disagreement=0.25,
    )


def make_prediction(
    probabilities=None,
    home_matches=20,
    away_matches=20,
    sufficient_data=True,
):
    if probabilities is None:
        probabilities = {
            "1X2": {
                "home_win": 0.60,
                "draw": 0.25,
                "away_win": 0.15,
            },
            "BTTS": {
                "yes": 0.55,
                "no": 0.45,
            },
        }

    return SimpleNamespace(
        raw_market_probabilities=probabilities,
        data_quality={
            "home_team_home_matches": home_matches,
            "away_team_away_matches": away_matches,
            "minimum_matches_required": 5,
            "sufficient_data": sufficient_data,
        },
    )


@pytest.fixture
def two_models():
    return {
        "Poisson": make_prediction(),
        "Dixon-Coles": make_prediction(
            {
                "1X2": {
                    "home_win": 0.62,
                    "draw": 0.24,
                    "away_win": 0.14,
                },
                "BTTS": {
                    "yes": 0.57,
                    "no": 0.43,
                },
            }
        ),
    }


def test_initializes_with_valid_configuration():
    engine = PredictionUncertaintyEngine(
        minimum_matches=5,
        preferred_matches=20,
    )

    assert engine.minimum_matches == 5
    assert engine.preferred_matches == 20


@pytest.mark.parametrize(
    "bad_value",
    [-1, True, 1.5, None],
)
def test_rejects_invalid_historical_sample_counts(engine, bad_value):
    prediction = make_prediction()
    prediction.data_quality["home_team_home_matches"] = bad_value

    with pytest.raises(PredictionUncertaintyError):
        engine.analyze({"Poisson": prediction})


def test_accepts_zero_historical_sample_as_insufficient(engine):
    prediction = make_prediction(
        home_matches=0,
        away_matches=20,
    )

    result = engine.analyze({"Poisson": prediction})

    assessment = result.markets["1X2"].outcomes["home_win"]

    assert assessment.minimum_historical_matches == 0
    assert assessment.data_sufficiency == 0.0
    assert assessment.confidence_level == "INSUFFICIENT"


def test_requires_non_empty_model_dictionary(engine):
    with pytest.raises(PredictionUncertaintyError):
        engine.analyze({})


def test_requires_prediction_market_probabilities(engine):
    invalid = SimpleNamespace(
        raw_market_probabilities=None,
        data_quality={},
    )

    with pytest.raises(PredictionUncertaintyError):
        engine.analyze({"Poisson": invalid})


def test_requires_data_quality_dictionary(engine):
    invalid = SimpleNamespace(
        raw_market_probabilities={"1X2": {"home": 0.5, "away": 0.5}},
        data_quality=None,
    )

    with pytest.raises(PredictionUncertaintyError):
        engine.analyze({"Poisson": invalid})


def test_requires_historical_sample_fields(engine):
    invalid = SimpleNamespace(
        raw_market_probabilities={"1X2": {"home": 0.5, "away": 0.5}},
        data_quality={},
    )

    with pytest.raises(PredictionUncertaintyError):
        engine.analyze({"Poisson": invalid})


@pytest.mark.parametrize(
    "bad_value",
    [-1, True, 1.5, None],
)
def test_rejects_invalid_historical_sample_counts(engine, bad_value):
    prediction = make_prediction()
    prediction.data_quality["home_team_home_matches"] = bad_value

    with pytest.raises(PredictionUncertaintyError):
        engine.analyze({"Poisson": prediction})


def test_rejects_invalid_market_probabilities(engine):
    prediction = make_prediction(
        {"1X2": {"home": 1.2, "away": -0.2}}
    )

    with pytest.raises(PredictionUncertaintyError):
        engine.analyze({"Poisson": prediction})


def test_rejects_non_numeric_market_probabilities(engine):
    prediction = make_prediction(
        {"1X2": {"home": "unknown", "away": 1.0}}
    )

    with pytest.raises(PredictionUncertaintyError):
        engine.analyze({"Poisson": prediction})


def test_rejects_boolean_market_probabilities(engine):
    prediction = make_prediction(
        {"1X2": {"home": True, "away": 0.0}}
    )

    with pytest.raises(PredictionUncertaintyError):
        engine.analyze({"Poisson": prediction})


def test_assesses_all_available_markets(engine, two_models):
    result = engine.analyze(two_models)

    assert set(result.markets) == {"1X2", "BTTS"}

    assert set(result.markets["1X2"].outcomes) == {
        "home_win",
        "draw",
        "away_win",
    }

    assert set(result.markets["BTTS"].outcomes) == {"yes", "no"}


def test_reports_model_count(engine, two_models):
    result = engine.analyze(two_models)

    assert result.model_count == 2


def test_calculates_mean_probability(engine, two_models):
    result = engine.analyze(two_models)

    assessment = result.markets["1X2"].outcomes["home_win"]

    assert assessment.mean_probability == pytest.approx(0.61)


def test_calculates_model_disagreement(engine, two_models):
    result = engine.analyze(two_models)

    assessment = result.markets["1X2"].outcomes["home_win"]

    assert assessment.model_disagreement == pytest.approx(0.02)


def test_calculates_data_sufficiency(engine, two_models):
    result = engine.analyze(two_models)

    assessment = result.markets["1X2"].outcomes["home_win"]

    assert assessment.minimum_historical_matches == 20
    assert assessment.data_sufficiency == pytest.approx(1.0)


def test_calculates_confidence_score(engine, two_models):
    result = engine.analyze(two_models)

    assessment = result.markets["1X2"].outcomes["home_win"]

    expected_agreement = 1.0 - (0.02 / 0.25)
    expected_score = 0.60 * 1.0 + 0.40 * expected_agreement

    assert assessment.confidence_score == pytest.approx(expected_score)


def test_high_confidence_requires_sufficient_data_and_model_agreement(
    engine,
    two_models,
):
    result = engine.analyze(two_models)

    assessment = result.markets["1X2"].outcomes["home_win"]

    assert assessment.confidence_level == "HIGH"


def test_low_sample_is_insufficient(engine):
    models = {
        "Poisson": make_prediction(
            home_matches=4,
            away_matches=20,
        ),
        "Dixon-Coles": make_prediction(
            home_matches=4,
            away_matches=20,
        ),
    }

    result = engine.analyze(models)

    assessment = result.markets["1X2"].outcomes["home_win"]

    assert assessment.minimum_historical_matches == 4
    assert assessment.confidence_level == "INSUFFICIENT"


def test_uses_lower_of_home_and_away_samples(engine):
    models = {
        "Poisson": make_prediction(
            home_matches=30,
            away_matches=8,
        ),
    }

    result = engine.analyze(models)

    assessment = result.markets["1X2"].outcomes["home_win"]

    assert assessment.minimum_historical_matches == 8


def test_marks_insufficient_data_flag_as_zero_sample(engine):
    models = {
        "Poisson": make_prediction(sufficient_data=False),
    }

    result = engine.analyze(models)

    assessment = result.markets["1X2"].outcomes["home_win"]

    assert assessment.minimum_historical_matches == 0
    assert assessment.confidence_level == "INSUFFICIENT"


def test_large_model_disagreement_reduces_confidence(engine):
    models = {
        "Poisson": make_prediction(
            {"1X2": {"home": 0.90, "away": 0.10}}
        ),
        "Dixon-Coles": make_prediction(
            {"1X2": {"home": 0.50, "away": 0.50}}
        ),
    }

    result = engine.analyze(models)

    assessment = result.markets["1X2"].outcomes["home"]

    assert assessment.model_disagreement == pytest.approx(0.40)
    assert assessment.confidence_score == pytest.approx(0.60)
    assert assessment.confidence_level == "LOW"


def test_warns_when_only_one_model_is_available(engine):
    result = engine.analyze({
        "Poisson": make_prediction(),
    })

    assert any(
        "Only one model" in warning
        for warning in result.warnings
    )


def test_single_model_cannot_receive_high_confidence(engine):
    result = engine.analyze({
        "Poisson": make_prediction(),
    })

    for market in result.markets.values():
        for outcome in market.outcomes.values():
            assert outcome.confidence_level != "HIGH"


def test_warns_that_models_may_share_underlying_data(engine, two_models):
    result = engine.analyze(two_models)

    assert any(
        "not independent confirmation" in warning
        for warning in result.warnings
    )


def test_warns_when_models_disagree_substantially(engine):
    models = {
        "Poisson": make_prediction(
            {"1X2": {"home": 0.90, "away": 0.10}}
        ),
        "Dixon-Coles": make_prediction(
            {"1X2": {"home": 0.50, "away": 0.50}}
        ),
    }

    result = engine.analyze(models)

    assessment = result.markets["1X2"].outcomes["home"]

    assert any(
        "disagree substantially" in warning
        for warning in assessment.warnings
    )


def test_warns_when_sample_is_below_preferred_size(engine):
    models = {
        "Poisson": make_prediction(
            home_matches=10,
            away_matches=10,
        ),
        "Dixon-Coles": make_prediction(
            home_matches=10,
            away_matches=10,
        ),
    }

    result = engine.analyze(models)

    assessment = result.markets["1X2"].outcomes["home_win"]

    assert any(
        "below the preferred" in warning
        for warning in assessment.warnings
    )


def test_handles_markets_available_from_only_one_model(engine):
    models = {
        "Poisson": make_prediction(),
        "Dixon-Coles": make_prediction(
            {"1X2": {"home_win": 0.6, "draw": 0.2, "away_win": 0.2}}
        ),
    }

    result = engine.analyze(models)

    assessment = result.markets["BTTS"].outcomes["yes"]

    assert len(assessment.model_probabilities) == 1

    assert any(
        "Not all models supplied" in warning
        for warning in assessment.warnings
    )


def test_summary_is_serializable(engine, two_models):
    result = engine.analyze(two_models)

    summary = result.summary()

    assert summary["model_count"] == 2
    assert "1X2" in summary["markets"]
    assert "home_win" in summary["markets"]["1X2"]["outcomes"]


def test_does_not_modify_original_model_probabilities(engine, two_models):
    original = two_models["Poisson"].raw_market_probabilities.copy()

    engine.analyze(two_models)

    assert two_models["Poisson"].raw_market_probabilities == original


def test_does_not_modify_original_data_quality(engine, two_models):
    original = two_models["Poisson"].data_quality.copy()

    engine.analyze(two_models)

    assert two_models["Poisson"].data_quality == original
