from types import SimpleNamespace

import pytest

from python.prediction.prediction_explainability_engine import (
    PredictionExplainabilityEngine,
    PredictionExplainabilityError,
)


@pytest.fixture
def engine():
    return PredictionExplainabilityEngine()


def make_model(
    home_goals=1.8,
    away_goals=1.1,
    home_sample=15,
    away_sample=14,
    sufficient_data=True,
    warnings=None,
    markets=None,
    scorelines=None,
):
    return SimpleNamespace(
        raw_market_probabilities=markets or {
            "1X2": {
                "home_win": 0.55,
                "draw": 0.25,
                "away_win": 0.20,
            },
            "BTTS": {
                "yes": 0.60,
                "no": 0.40,
            },
        },
        raw_scoreline_probabilities=scorelines or {
            "1-0": 0.20,
            "1-1": 0.18,
            "2-0": 0.15,
            "0-0": 0.10,
        },
        expected_goals={
            "home": home_goals,
            "away": away_goals,
        },
        data_quality={
            "home_team_home_matches": home_sample,
            "away_team_away_matches": away_sample,
            "minimum_matches_required": 5,
            "sufficient_data": sufficient_data,
        },
        warnings=warnings or [],
    )


def make_prediction(models=None, warnings=None):
    return SimpleNamespace(
        home_team="Arsenal",
        away_team="Chelsea",
        fixture_date="2026-12-30",
        model_predictions=models if models is not None else {
            "Poisson": make_model(),
            "Dixon-Coles": make_model(
                home_goals=1.7,
                away_goals=1.2,
                markets={
                    "1X2": {
                        "home_win": 0.52,
                        "draw": 0.28,
                        "away_win": 0.20,
                    },
                    "BTTS": {
                        "yes": 0.58,
                        "no": 0.42,
                    },
                },
            ),
        },
        warnings=warnings or [],
    )


def test_initializes_with_default_configuration(engine):
    assert engine.top_scorelines == 5


@pytest.mark.parametrize("value", [0, -1, True, 1.5, None])
def test_rejects_invalid_top_scorelines(value):
    with pytest.raises(PredictionExplainabilityError):
        PredictionExplainabilityEngine(top_scorelines=value)


def test_explains_fixture_identity(engine):
    result = engine.analyze(make_prediction())

    assert result.home_team == "Arsenal"
    assert result.away_team == "Chelsea"
    assert result.fixture_date == "2026-12-30"


def test_reports_model_count(engine):
    result = engine.analyze(make_prediction())

    assert result.model_count == 2


def test_explains_expected_goals(engine):
    result = engine.analyze(make_prediction())

    explanation = result.model_explanations["Poisson"]

    assert explanation.expected_home_goals == 1.8
    assert explanation.expected_away_goals == 1.1
    assert explanation.expected_goal_difference == pytest.approx(0.7)
    assert explanation.expected_total_goals == pytest.approx(2.9)


def test_describes_home_team_expected_goal_advantage(engine):
    result = engine.analyze(make_prediction())

    text = result.model_explanations["Poisson"].goal_expectation_summary

    assert "higher expected goals for the home team" in text


def test_describes_away_team_expected_goal_advantage(engine):
    prediction = make_prediction(
        models={"Poisson": make_model(home_goals=0.8, away_goals=1.5)}
    )

    result = engine.analyze(prediction)

    text = result.model_explanations["Poisson"].goal_expectation_summary

    assert "higher expected goals for the away team" in text


def test_describes_equal_expected_goals(engine):
    prediction = make_prediction(
        models={"Poisson": make_model(home_goals=1.2, away_goals=1.2)}
    )

    result = engine.analyze(prediction)

    text = result.model_explanations["Poisson"].goal_expectation_summary

    assert "equal expected goals" in text


def test_ranks_market_outcomes(engine):
    result = engine.analyze(make_prediction())

    market = result.model_explanations["Poisson"].market_explanations["1X2"]

    assert market.most_likely_outcome == "home_win"
    assert market.most_likely_probability == 0.55
    assert market.least_likely_outcome == "away_win"
    assert market.least_likely_probability == 0.20


def test_calculates_market_probability_spread(engine):
    result = engine.analyze(make_prediction())

    market = result.model_explanations["Poisson"].market_explanations["1X2"]

    assert market.probability_spread == pytest.approx(0.35)


def test_ranks_scorelines_by_probability(engine):
    result = engine.analyze(make_prediction())

    scorelines = result.model_explanations["Poisson"].top_scorelines

    assert scorelines[0]["scoreline"] == "1-0"
    assert scorelines[0]["probability"] == 0.20
    assert scorelines[0]["rank"] == 1


def test_limits_number_of_scorelines():
    engine = PredictionExplainabilityEngine(top_scorelines=2)

    result = engine.analyze(make_prediction())

    scorelines = result.model_explanations["Poisson"].top_scorelines

    assert len(scorelines) == 2


def test_reports_historical_sample_information(engine):
    result = engine.analyze(make_prediction())

    sample = result.model_explanations["Poisson"].historical_sample

    assert sample["home_team_home_matches"] == 15
    assert sample["away_team_away_matches"] == 14
    assert sample["minimum_matches_required"] == 5
    assert sample["sufficient_data"] is True


def test_warns_when_historical_data_is_insufficient(engine):
    prediction = make_prediction(
        models={
            "Poisson": make_model(
                home_sample=3,
                away_sample=12,
                sufficient_data=False,
            )
        }
    )

    result = engine.analyze(prediction)

    explanation = result.model_explanations["Poisson"]

    assert explanation.data_quality_warnings
    assert any(
        "insufficient historical data" in warning
        for warning in explanation.data_quality_warnings
    )


def test_preserves_model_warnings(engine):
    prediction = make_prediction(
        models={
            "Poisson": make_model(warnings=["Limited scoreline coverage."])
        }
    )

    result = engine.analyze(prediction)

    assert (
        "Limited scoreline coverage."
        in result.model_explanations["Poisson"].model_warnings
    )


def test_compares_common_market_outcomes(engine):
    result = engine.analyze(make_prediction())

    comparison = result.market_comparisons["1X2.home_win"]

    assert comparison.model_probabilities == {
        "Poisson": 0.55,
        "Dixon-Coles": 0.52,
    }
    assert comparison.mean_probability == pytest.approx(0.535)
    assert comparison.disagreement == pytest.approx(0.03)


def test_classifies_close_model_agreement(engine):
    result = engine.analyze(make_prediction())

    comparison = result.market_comparisons["1X2.home_win"]

    assert comparison.comparison_summary == "Models are closely aligned."


def test_classifies_substantial_model_disagreement(engine):
    prediction = make_prediction(
        models={
            "Poisson": make_model(
                markets={"1X2": {"home_win": 0.80, "draw": 0.10, "away_win": 0.10}}
            ),
            "Dixon-Coles": make_model(
                markets={"1X2": {"home_win": 0.50, "draw": 0.30, "away_win": 0.20}}
            ),
        }
    )

    result = engine.analyze(prediction)

    comparison = result.market_comparisons["1X2.home_win"]

    assert comparison.disagreement == pytest.approx(0.30)
    assert comparison.comparison_summary == "Models show substantial disagreement."


def test_skips_outcomes_available_from_only_one_model(engine):
    prediction = make_prediction(
        models={
            "Poisson": make_model(
                markets={"1X2": {"home_win": 0.55, "draw": 0.25}}
            ),
            "Dixon-Coles": make_model(
                markets={"1X2": {"home_win": 0.52, "away_win": 0.20}}
            ),
        }
    )

    result = engine.analyze(prediction)

    assert "1X2.home_win" in result.market_comparisons
    assert "1X2.draw" not in result.market_comparisons
    assert "1X2.away_win" not in result.market_comparisons


def test_warns_when_only_one_model_is_available(engine):
    prediction = make_prediction(models={"Poisson": make_model()})

    result = engine.analyze(prediction)

    assert any(
        "Only one model is available" in item
        for item in result.overall_summary
    )


def test_rejects_empty_model_dictionary(engine):
    prediction = make_prediction(models={})

    with pytest.raises(PredictionExplainabilityError):
        engine.analyze(prediction)


def test_rejects_missing_expected_goal_fields(engine):
    model = make_model()
    model.expected_goals = {"home": 1.5}

    prediction = make_prediction(models={"Poisson": model})

    with pytest.raises(PredictionExplainabilityError):
        engine.analyze(prediction)


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), True, "1.2"])
def test_rejects_invalid_expected_goals(engine, value):
    model = make_model()
    model.expected_goals["home"] = value

    prediction = make_prediction(models={"Poisson": model})

    with pytest.raises(PredictionExplainabilityError):
        engine.analyze(prediction)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("inf"), float("nan"), True, "0.5"])
def test_rejects_invalid_market_probabilities(engine, value):
    model = make_model()
    model.raw_market_probabilities["1X2"]["home_win"] = value

    prediction = make_prediction(models={"Poisson": model})

    with pytest.raises(PredictionExplainabilityError):
        engine.analyze(prediction)


@pytest.mark.parametrize("scoreline", ["1:0", "1-0-2", "home-win", ""])
def test_rejects_invalid_scoreline_format(engine, scoreline):
    model = make_model(scorelines={scoreline: 0.5})

    prediction = make_prediction(models={"Poisson": model})

    with pytest.raises(PredictionExplainabilityError):
        engine.analyze(prediction)


def test_summary_is_serializable(engine):
    result = engine.analyze(make_prediction())

    summary = result.summary()

    assert summary["home_team"] == "Arsenal"
    assert summary["model_count"] == 2
    assert "Poisson" in summary["model_explanations"]
    assert "1X2.home_win" in summary["market_comparisons"]


def test_does_not_modify_original_market_probabilities(engine):
    prediction = make_prediction()
    original = {
        name: {
            market: dict(outcomes)
            for market, outcomes in model.raw_market_probabilities.items()
        }
        for name, model in prediction.model_predictions.items()
    }

    engine.analyze(prediction)

    for name, model in prediction.model_predictions.items():
        assert model.raw_market_probabilities == original[name]


def test_does_not_modify_original_scoreline_probabilities(engine):
    prediction = make_prediction()
    original = {
        name: dict(model.raw_scoreline_probabilities)
        for name, model in prediction.model_predictions.items()
    }

    engine.analyze(prediction)

    for name, model in prediction.model_predictions.items():
        assert model.raw_scoreline_probabilities == original[name]


def test_does_not_modify_original_expected_goals(engine):
    prediction = make_prediction()
    original = {
        name: dict(model.expected_goals)
        for name, model in prediction.model_predictions.items()
    }

    engine.analyze(prediction)

    for name, model in prediction.model_predictions.items():
        assert model.expected_goals == original[name]


def test_includes_fixture_warnings(engine):
    prediction = make_prediction(warnings=["Fixture analysis incomplete."])

    result = engine.analyze(prediction)

    assert "Fixture analysis incomplete." in result.warnings