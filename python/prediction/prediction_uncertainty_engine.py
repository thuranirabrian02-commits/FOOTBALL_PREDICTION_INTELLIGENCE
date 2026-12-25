
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any


class PredictionUncertaintyError(Exception):
    """Raised when prediction uncertainty cannot be assessed."""


@dataclass
class OutcomeConfidence:
    """Confidence assessment for one outcome in one market."""

    outcome: str
    model_probabilities: dict[str, float]
    mean_probability: float
    model_disagreement: float
    minimum_historical_matches: int
    data_sufficiency: float
    confidence_score: float
    confidence_level: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class MarketConfidence:
    """Confidence assessments for every outcome in a market."""

    market: str
    outcomes: dict[str, OutcomeConfidence]


@dataclass
class PredictionUncertaintyResult:
    """Complete uncertainty and confidence assessment."""

    model_count: int
    markets: dict[str, MarketConfidence]
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return asdict(self)


class PredictionUncertaintyEngine:
    """
    Assess prediction confidence without changing model probabilities.

    Confidence considers:
    - Agreement between available models.
    - Historical home and away sample sufficiency.

    Poisson and Dixon-Coles can share the same historical data.
    Agreement is therefore a consistency check, not independent
    statistical confirmation.

    This engine does not calibrate probabilities or guarantee outcomes.
    """

    def __init__(
        self,
        minimum_matches: int = 5,
        preferred_matches: int = 20,
        maximum_disagreement: float = 0.25,
        data_weight: float = 0.60,
        agreement_weight: float = 0.40,
    ) -> None:
        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches < 1
        ):
            raise PredictionUncertaintyError(
                "minimum_matches must be a positive integer."
            )

        if (
            isinstance(preferred_matches, bool)
            or not isinstance(preferred_matches, int)
            or preferred_matches < minimum_matches
        ):
            raise PredictionUncertaintyError(
                "preferred_matches must be an integer "
                "at least equal to minimum_matches."
            )

        if (
            isinstance(maximum_disagreement, bool)
            or not isinstance(maximum_disagreement, (int, float))
            or not isfinite(float(maximum_disagreement))
            or not 0 < float(maximum_disagreement) <= 1
        ):
            raise PredictionUncertaintyError(
                "maximum_disagreement must be between 0 and 1."
            )

        for name, value in (
            ("data_weight", data_weight),
            ("agreement_weight", agreement_weight),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(float(value))
                or float(value) < 0
            ):
                raise PredictionUncertaintyError(
                    f"{name} must be finite and non-negative."
                )

        if not isclose_sum(data_weight, agreement_weight):
            raise PredictionUncertaintyError(
                "data_weight and agreement_weight must sum to 1."
            )

        self.minimum_matches = minimum_matches
        self.preferred_matches = preferred_matches
        self.maximum_disagreement = float(maximum_disagreement)
        self.data_weight = float(data_weight)
        self.agreement_weight = float(agreement_weight)

    @staticmethod
    def _validate_models(
        model_predictions: dict[str, Any],
    ) -> None:
        if not isinstance(model_predictions, dict) or not model_predictions:
            raise PredictionUncertaintyError(
                "model_predictions must be a non-empty dictionary."
            )

        for name, prediction in model_predictions.items():
            if not isinstance(name, str) or not name.strip():
                raise PredictionUncertaintyError(
                    "Every model must have a non-empty string name."
                )

            if not isinstance(
                getattr(prediction, "raw_market_probabilities", None),
                dict,
            ):
                raise PredictionUncertaintyError(
                    f"{name} must provide raw_market_probabilities."
                )

            if not isinstance(
                getattr(prediction, "data_quality", None),
                dict,
            ):
                raise PredictionUncertaintyError(
                    f"{name} must provide a data_quality dictionary."
                )

    @staticmethod
    def _validate_market(
        market: str,
        values: Any,
        model_name: str,
    ) -> dict[str, float]:
        if not isinstance(values, dict) or not values:
            raise PredictionUncertaintyError(
                f"{model_name} market {market} must contain outcomes."
            )

        validated: dict[str, float] = {}

        for outcome, probability in values.items():
            if not isinstance(outcome, str) or not outcome.strip():
                raise PredictionUncertaintyError(
                    f"{model_name} market {market} has an invalid outcome."
                )

            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not isfinite(float(probability))
                or not 0 <= float(probability) <= 1
            ):
                raise PredictionUncertaintyError(
                    f"{model_name} market {market} contains "
                    "an invalid probability."
                )

            validated[outcome] = float(probability)

        return validated

    def _historical_sample_count(
        self,
        model_name: str,
        data_quality: dict[str, Any],
    ) -> int:
        required_fields = (
            "home_team_home_matches",
            "away_team_away_matches",
            "minimum_matches_required",
            "sufficient_data",
        )

        for field_name in required_fields:
            if field_name not in data_quality:
                raise PredictionUncertaintyError(
                    f"{model_name} data_quality is missing "
                    f"{field_name}."
                )

        home_count = data_quality["home_team_home_matches"]
        away_count = data_quality["away_team_away_matches"]
        required_count = data_quality["minimum_matches_required"]
        sufficient_data = data_quality["sufficient_data"]

        for field_name, value in (
            ("home_team_home_matches", home_count),
            ("away_team_away_matches", away_count),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise PredictionUncertaintyError(
                    f"{model_name} data_quality field "
                    f"{field_name} must be a non-negative integer."
                )

        if (
            isinstance(required_count, bool)
            or not isinstance(required_count, int)
            or required_count < 1
        ):
            raise PredictionUncertaintyError(
                f"{model_name} data_quality field "
                "minimum_matches_required must be a positive integer."
            )

        if not isinstance(sufficient_data, bool):
            raise PredictionUncertaintyError(
                f"{model_name} data_quality field "
                "sufficient_data must be a boolean."
            )

        if not sufficient_data:
            return 0

        # Use actual historical samples, not the configured threshold.
        return min(home_count, away_count)

    def _confidence_level(
        self,
        score: float,
        sample_count: int,
        model_count: int,
    ) -> str:
        if sample_count < self.minimum_matches:
            return "INSUFFICIENT"

        if score >= 0.80 and model_count >= 2:
            return "HIGH"

        if score >= 0.55:
            return "MEDIUM"

        return "LOW"

    def analyze(
        self,
        model_predictions: dict[str, Any],
    ) -> PredictionUncertaintyResult:
        """Assess all markets available from supplied model predictions."""

        self._validate_models(model_predictions)

        warnings: list[str] = []

        if len(model_predictions) == 1:
            warnings.append(
                "Only one model was available. Model agreement "
                "cannot be assessed reliably; HIGH confidence "
                "will not be assigned."
            )

        if len(model_predictions) > 1:
            warnings.append(
                "Model agreement is a consistency check, not "
                "independent confirmation. Some models may share "
                "the same underlying historical data."
            )

        model_markets: dict[
            str,
            dict[str, dict[str, float]],
        ] = {}

        model_samples: dict[str, int] = {}

        for model_name, prediction in model_predictions.items():
            model_samples[model_name] = self._historical_sample_count(
                model_name,
                prediction.data_quality,
            )

            for market, values in prediction.raw_market_probabilities.items():
                if not isinstance(market, str) or not market.strip():
                    raise PredictionUncertaintyError(
                        f"{model_name} contains an invalid market name."
                    )

                model_markets.setdefault(market, {})[model_name] = (
                    self._validate_market(
                        market,
                        values,
                        model_name,
                    )
                )

        if not model_markets:
            raise PredictionUncertaintyError(
                "No market probabilities were available."
            )

        results: dict[str, MarketConfidence] = {}

        for market, predictions_by_model in model_markets.items():
            outcome_names = set()

            for values in predictions_by_model.values():
                outcome_names.update(values)

            outcome_results: dict[str, OutcomeConfidence] = {}

            for outcome in sorted(outcome_names):
                probabilities: dict[str, float] = {}
                local_warnings: list[str] = []

                for model_name, values in predictions_by_model.items():
                    if outcome in values:
                        probabilities[model_name] = values[outcome]

                if not probabilities:
                    continue

                sample_counts = [
                    model_samples[name]
                    for name in probabilities
                ]

                minimum_sample = min(sample_counts)

                if len(probabilities) != len(model_predictions):
                    local_warnings.append(
                        "Not all models supplied this market outcome."
                    )

                if minimum_sample < self.minimum_matches:
                    local_warnings.append(
                        "Historical sample is below the minimum "
                        "required for reliable confidence assessment."
                    )

                probability_values = list(probabilities.values())

                mean_probability = sum(probability_values) / len(
                    probability_values
                )

                disagreement = (
                    max(probability_values) - min(probability_values)
                )

                agreement_score = max(
                    0.0,
                    1.0 - (
                        disagreement / self.maximum_disagreement
                    ),
                )

                data_sufficiency = min(
                    1.0,
                    minimum_sample / self.preferred_matches,
                )

                confidence_score = (
                    self.data_weight * data_sufficiency
                    + self.agreement_weight * agreement_score
                )

                confidence_level = self._confidence_level(
                    confidence_score,
                    minimum_sample,
                    len(probabilities),
                )

                if disagreement > self.maximum_disagreement:
                    confidence_level = "LOW"
                    local_warnings.append(
                        "Models disagree substantially on this outcome."
                    )

                if minimum_sample < self.preferred_matches:
                    local_warnings.append(
                        "Historical sample is below the preferred "
                        "sample size."
                    )

                if len(probabilities) == 1 and confidence_level == "HIGH":
                    confidence_level = "MEDIUM"

                outcome_results[outcome] = OutcomeConfidence(
                    outcome=outcome,
                    model_probabilities=probabilities,
                    mean_probability=mean_probability,
                    model_disagreement=disagreement,
                    minimum_historical_matches=minimum_sample,
                    data_sufficiency=data_sufficiency,
                    confidence_score=confidence_score,
                    confidence_level=confidence_level,
                    warnings=local_warnings,
                )

            results[market] = MarketConfidence(
                market=market,
                outcomes=outcome_results,
            )

        return PredictionUncertaintyResult(
            model_count=len(model_predictions),
            markets=results,
            warnings=warnings,
        )


def isclose_sum(first: float, second: float) -> bool:
    """Check whether two weights sum to one."""
    return abs(float(first) + float(second) - 1.0) <= 1e-9
