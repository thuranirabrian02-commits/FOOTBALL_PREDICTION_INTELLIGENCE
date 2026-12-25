from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any


class PredictionExplainabilityError(Exception):
    """Raised when a prediction cannot be explained safely."""


@dataclass
class MarketOutcomeExplanation:
    """Probability ranking for the outcomes in one market."""

    market: str
    outcomes: dict[str, float]
    most_likely_outcome: str
    most_likely_probability: float
    least_likely_outcome: str
    least_likely_probability: float
    probability_spread: float


@dataclass
class ModelPredictionExplanation:
    """Explanation of one model's prediction for a fixture."""

    model_name: str
    expected_home_goals: float
    expected_away_goals: float
    expected_goal_difference: float
    expected_total_goals: float
    goal_expectation_summary: str
    market_explanations: dict[str, MarketOutcomeExplanation]
    top_scorelines: list[dict[str, Any]]
    historical_sample: dict[str, Any]
    data_quality_warnings: list[str] = field(default_factory=list)
    model_warnings: list[str] = field(default_factory=list)


@dataclass
class MarketModelComparison:
    """Describes the range of model estimates for one market outcome."""

    market: str
    outcome: str
    model_probabilities: dict[str, float]
    mean_probability: float
    minimum_probability: float
    maximum_probability: float
    disagreement: float
    comparison_summary: str


@dataclass
class PredictionExplanationResult:
    """Complete explainability report for one fixture."""

    home_team: str
    away_team: str
    fixture_date: str
    model_count: int
    model_explanations: dict[str, ModelPredictionExplanation]
    market_comparisons: dict[str, MarketModelComparison]
    overall_summary: list[str]
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return asdict(self)


class PredictionExplainabilityEngine:
    """
    Explain existing model predictions without changing their probabilities.

    The engine reports:
    - Expected-goal balance.
    - Ranked market outcomes.
    - Most probable scorelines.
    - Historical sample information.
    - Existing model and data-quality warnings.
    - Differences between model estimates.

    Explanations are descriptive. They do not establish causation,
    guarantee outcomes, or represent independently measured feature
    importance.
    """

    def __init__(self, top_scorelines: int = 5) -> None:
        if (
            isinstance(top_scorelines, bool)
            or not isinstance(top_scorelines, int)
            or top_scorelines < 1
        ):
            raise PredictionExplainabilityError(
                "top_scorelines must be a positive integer."
            )

        self.top_scorelines = top_scorelines

    @staticmethod
    def _validate_probability(
        probability: Any,
        description: str,
    ) -> float:
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not isfinite(float(probability))
            or not 0 <= float(probability) <= 1
        ):
            raise PredictionExplainabilityError(
                f"{description} must be a finite probability between 0 and 1."
            )

        return float(probability)

    @staticmethod
    def _validate_non_negative_number(
        value: Any,
        description: str,
    ) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(float(value))
            or float(value) < 0
        ):
            raise PredictionExplainabilityError(
                f"{description} must be a finite non-negative number."
            )

        return float(value)

    @classmethod
    def _validate_models(cls, prediction: Any) -> dict[str, Any]:
        models = getattr(prediction, "model_predictions", None)

        if not isinstance(models, dict) or not models:
            raise PredictionExplainabilityError(
                "Prediction must contain a non-empty model_predictions dictionary."
            )

        for model_name, model in models.items():
            if not isinstance(model_name, str) or not model_name.strip():
                raise PredictionExplainabilityError(
                    "Every model must have a non-empty string name."
                )

            if not isinstance(
                getattr(model, "raw_market_probabilities", None), dict
            ):
                raise PredictionExplainabilityError(
                    f"{model_name} must provide raw_market_probabilities."
                )

            if not isinstance(
                getattr(model, "raw_scoreline_probabilities", None), dict
            ):
                raise PredictionExplainabilityError(
                    f"{model_name} must provide raw_scoreline_probabilities."
                )

            if not isinstance(getattr(model, "expected_goals", None), dict):
                raise PredictionExplainabilityError(
                    f"{model_name} must provide expected_goals."
                )

            if not isinstance(getattr(model, "data_quality", None), dict):
                raise PredictionExplainabilityError(
                    f"{model_name} must provide data_quality."
                )

        return models

    @classmethod
    def _explain_market(
        cls,
        market_name: str,
        outcomes: Any,
    ) -> MarketOutcomeExplanation:
        if not isinstance(market_name, str) or not market_name.strip():
            raise PredictionExplainabilityError(
                "Market names must be non-empty strings."
            )

        if not isinstance(outcomes, dict) or not outcomes:
            raise PredictionExplainabilityError(
                f"Market {market_name} must contain at least one outcome."
            )

        validated: dict[str, float] = {}

        for outcome, probability in outcomes.items():
            if not isinstance(outcome, str) or not outcome.strip():
                raise PredictionExplainabilityError(
                    f"Market {market_name} contains an invalid outcome name."
                )

            validated[outcome] = cls._validate_probability(
                probability,
                f"{market_name}.{outcome}",
            )

        ranked = sorted(
            validated.items(),
            key=lambda item: (-item[1], item[0]),
        )

        most_likely_outcome, most_likely_probability = ranked[0]
        least_likely_outcome, least_likely_probability = ranked[-1]

        return MarketOutcomeExplanation(
            market=market_name,
            outcomes=validated,
            most_likely_outcome=most_likely_outcome,
            most_likely_probability=most_likely_probability,
            least_likely_outcome=least_likely_outcome,
            least_likely_probability=least_likely_probability,
            probability_spread=(
                most_likely_probability - least_likely_probability
            ),
        )

    @classmethod
    def _explain_scorelines(
        cls,
        scorelines: Any,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not isinstance(scorelines, dict):
            raise PredictionExplainabilityError(
                "raw_scoreline_probabilities must be a dictionary."
            )

        validated: list[tuple[str, float]] = []

        for scoreline, probability in scorelines.items():
            if not isinstance(scoreline, str) or not scoreline.strip():
                raise PredictionExplainabilityError(
                    "Scoreline names must be non-empty strings."
                )

            parts = scoreline.split("-")

            if (
                len(parts) != 2
                or not all(part.isdigit() for part in parts)
            ):
                raise PredictionExplainabilityError(
                    f"Invalid scoreline format: {scoreline!r}."
                )

            validated_probability = cls._validate_probability(
                probability,
                f"Scoreline {scoreline}",
            )

            validated.append((scoreline, validated_probability))

        validated.sort(key=lambda item: (-item[1], item[0]))

        return [
            {
                "scoreline": scoreline,
                "probability": probability,
                "rank": index,
            }
            for index, (scoreline, probability) in enumerate(
                validated[:limit],
                start=1,
            )
        ]

    @staticmethod
    def _goal_expectation_summary(
        home_goals: float,
        away_goals: float,
    ) -> str:
        difference = home_goals - away_goals

        if difference > 0:
            direction = "higher expected goals for the home team"
        elif difference < 0:
            direction = "higher expected goals for the away team"
        else:
            direction = "equal expected goals for both teams"

        return (
            f"The model estimates {home_goals:.3f} home goals and "
            f"{away_goals:.3f} away goals, indicating {direction}."
        )

    @classmethod
    def _explain_model(
        cls,
        model_name: str,
        model: Any,
        top_scorelines: int,
    ) -> ModelPredictionExplanation:
        expected_goals = model.expected_goals

        if (
            "home" not in expected_goals
            or "away" not in expected_goals
        ):
            raise PredictionExplainabilityError(
                f"{model_name} expected_goals must contain 'home' and 'away'."
            )

        home_goals = cls._validate_non_negative_number(
            expected_goals["home"],
            f"{model_name} home expected goals",
        )
        away_goals = cls._validate_non_negative_number(
            expected_goals["away"],
            f"{model_name} away expected goals",
        )

        market_explanations = {
            market: cls._explain_market(market, outcomes)
            for market, outcomes in model.raw_market_probabilities.items()
        }

        scorelines = cls._explain_scorelines(
            model.raw_scoreline_probabilities,
            top_scorelines,
        )

        data_quality = dict(model.data_quality)

        home_sample = data_quality.get("home_team_home_matches")
        away_sample = data_quality.get("away_team_away_matches")

        historical_sample = {
            "home_team_home_matches": home_sample,
            "away_team_away_matches": away_sample,
            "minimum_matches_required": data_quality.get(
                "minimum_matches_required"
            ),
            "sufficient_data": data_quality.get("sufficient_data"),
        }

        quality_warnings: list[str] = []

        if data_quality.get("sufficient_data") is False:
            quality_warnings.append(
                "The model reports insufficient historical data."
            )

        if (
            isinstance(home_sample, int)
            and not isinstance(home_sample, bool)
            and isinstance(away_sample, int)
            and not isinstance(away_sample, bool)
        ):
            if home_sample < 5 or away_sample < 5:
                quality_warnings.append(
                    "At least one team has fewer than five relevant "
                    "historical matches."
                )

        model_warnings = getattr(model, "warnings", [])

        if not isinstance(model_warnings, list):
            raise PredictionExplainabilityError(
                f"{model_name} warnings must be a list."
            )

        return ModelPredictionExplanation(
            model_name=model_name,
            expected_home_goals=home_goals,
            expected_away_goals=away_goals,
            expected_goal_difference=home_goals - away_goals,
            expected_total_goals=home_goals + away_goals,
            goal_expectation_summary=cls._goal_expectation_summary(
                home_goals,
                away_goals,
            ),
            market_explanations=market_explanations,
            top_scorelines=scorelines,
            historical_sample=historical_sample,
            data_quality_warnings=quality_warnings,
            model_warnings=list(model_warnings),
        )

    @staticmethod
    def _compare_models(
        model_explanations: dict[str, ModelPredictionExplanation],
    ) -> dict[str, MarketModelComparison]:
        collected: dict[str, dict[str, dict[str, float]]] = {}

        for model_name, explanation in model_explanations.items():
            for market, market_explanation in (
                explanation.market_explanations.items()
            ):
                for outcome, probability in (
                    market_explanation.outcomes.items()
                ):
                    collected.setdefault(market, {}).setdefault(
                        outcome, {}
                    )[model_name] = probability

        comparisons: dict[str, MarketModelComparison] = {}

        for market, outcomes in collected.items():
            for outcome, probabilities in outcomes.items():
                if len(probabilities) < 2:
                    continue

                values = list(probabilities.values())
                minimum = min(values)
                maximum = max(values)
                disagreement = maximum - minimum
                mean = sum(values) / len(values)

                if disagreement <= 0.05:
                    description = "Models are closely aligned."
                elif disagreement <= 0.15:
                    description = "Models show some disagreement."
                else:
                    description = "Models show substantial disagreement."

                key = f"{market}.{outcome}"

                comparisons[key] = MarketModelComparison(
                    market=market,
                    outcome=outcome,
                    model_probabilities=dict(probabilities),
                    mean_probability=mean,
                    minimum_probability=minimum,
                    maximum_probability=maximum,
                    disagreement=disagreement,
                    comparison_summary=description,
                )

        return comparisons

    def analyze(self, prediction: Any) -> PredictionExplanationResult:
        """Create an explainability report from a unified fixture result."""
        models = self._validate_models(prediction)

        home_team = getattr(prediction, "home_team", None)
        away_team = getattr(prediction, "away_team", None)
        fixture_date = getattr(prediction, "fixture_date", None)

        if (
            not isinstance(home_team, str)
            or not home_team.strip()
            or not isinstance(away_team, str)
            or not away_team.strip()
        ):
            raise PredictionExplainabilityError(
                "Prediction must contain valid home_team and away_team names."
            )

        if not isinstance(fixture_date, str) or not fixture_date.strip():
            raise PredictionExplainabilityError(
                "Prediction must contain a valid fixture_date string."
            )

        model_explanations = {
            name: self._explain_model(
                name,
                model,
                self.top_scorelines,
            )
            for name, model in models.items()
        }

        comparisons = self._compare_models(model_explanations)

        overall_summary = [
            (
                f"{name}: {explanation.goal_expectation_summary}"
            )
            for name, explanation in model_explanations.items()
        ]

        if len(models) == 1:
            overall_summary.append(
                "Only one model is available; cross-model agreement "
                "cannot be assessed."
            )
        elif not comparisons:
            overall_summary.append(
                "No common market outcomes were available for model comparison."
            )
        else:
            overall_summary.append(
                f"Compared {len(comparisons)} market outcomes across models. "
                "Model agreement is a consistency check, not independent "
                "confirmation."
            )

        warnings = list(getattr(prediction, "warnings", []) or [])

        for name, explanation in model_explanations.items():
            warnings.extend(
                f"{name}: {warning}"
                for warning in explanation.data_quality_warnings
            )
            warnings.extend(
                f"{name}: {warning}"
                for warning in explanation.model_warnings
            )

        return PredictionExplanationResult(
            home_team=home_team,
            away_team=away_team,
            fixture_date=fixture_date,
            model_count=len(models),
            model_explanations=model_explanations,
            market_comparisons=comparisons,
            overall_summary=overall_summary,
            warnings=warnings,
        )