
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


class MarketOddsValueError(ValueError):
    """Raised when market odds or model probabilities are invalid."""


@dataclass
class MarketOutcomeValue:
    market: str
    outcome: str
    decimal_odds: float
    model_probability: float
    raw_implied_probability: float
    adjusted_implied_probability: float
    probability_edge: float
    expected_value: float
    value_status: str

    def summary(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MarketValueAssessmentResult:
    assessments: dict[str, dict[str, MarketOutcomeValue]]
    market_overrounds: dict[str, float]
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "assessments": {
                market: {
                    outcome: assessment.summary()
                    for outcome, assessment in outcomes.items()
                }
                for market, outcomes in self.assessments.items()
            },
            "market_overrounds": dict(self.market_overrounds),
            "warnings": list(self.warnings),
        }


class MarketOddsValueEngine:
    """
    Compares model probabilities with bookmaker decimal odds.

    Expected value is calculated per one unit staked:

        EV = (model_probability * decimal_odds) - 1

    Bookmaker implied probabilities are normalized within each market
    to remove the proportional effect of the bookmaker margin.
    """

    def __init__(
        self,
        *,
        minimum_probability_edge: float = 0.02,
        minimum_expected_value: float = 0.02,
        probability_tolerance: float = 1e-9,
    ) -> None:
        self.minimum_probability_edge = float(
            minimum_probability_edge
        )
        self.minimum_expected_value = float(
            minimum_expected_value
        )
        self.probability_tolerance = float(probability_tolerance)

        if (
            not np.isfinite(self.minimum_probability_edge)
            or self.minimum_probability_edge < 0
        ):
            raise MarketOddsValueError(
                "minimum_probability_edge must be finite and non-negative."
            )

        if (
            not np.isfinite(self.minimum_expected_value)
            or self.minimum_expected_value < 0
        ):
            raise MarketOddsValueError(
                "minimum_expected_value must be finite and non-negative."
            )

        if (
            not np.isfinite(self.probability_tolerance)
            or self.probability_tolerance <= 0
        ):
            raise MarketOddsValueError(
                "probability_tolerance must be finite and positive."
            )

    @staticmethod
    def _validate_market_name(value: Any, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise MarketOddsValueError(
                f"{field_name} must be a non-empty string."
            )
        return value.strip()

    def _validate_market_data(
        self,
        market: str,
        odds: dict[str, Any],
        probabilities: dict[str, Any],
    ) -> tuple[dict[str, float], dict[str, float]]:
        if not isinstance(odds, dict) or not odds:
            raise MarketOddsValueError(
                f"{market}: odds must be a non-empty dictionary."
            )

        if not isinstance(probabilities, dict) or not probabilities:
            raise MarketOddsValueError(
                f"{market}: probabilities must be a non-empty dictionary."
            )

        if set(odds) != set(probabilities):
            raise MarketOddsValueError(
                f"{market}: odds and probability outcomes must match exactly."
            )

        validated_odds: dict[str, float] = {}
        validated_probabilities: dict[str, float] = {}

        for outcome in odds:
            if not isinstance(outcome, str) or not outcome.strip():
                raise MarketOddsValueError(
                    f"{market}: outcome names must be non-empty strings."
                )

            try:
                decimal_odds = float(odds[outcome])
                probability = float(probabilities[outcome])
            except (TypeError, ValueError) as exc:
                raise MarketOddsValueError(
                    f"{market}/{outcome}: values must be numeric."
                ) from exc

            if not np.isfinite(decimal_odds) or decimal_odds <= 1:
                raise MarketOddsValueError(
                    f"{market}/{outcome}: decimal odds must be finite and greater than 1."
                )

            if (
                not np.isfinite(probability)
                or probability < 0
                or probability > 1
            ):
                raise MarketOddsValueError(
                    f"{market}/{outcome}: probability must be between 0 and 1."
                )

            validated_odds[outcome.strip()] = decimal_odds
            validated_probabilities[outcome.strip()] = probability

        probability_total = sum(validated_probabilities.values())

        if not np.isclose(
            probability_total,
            1.0,
            atol=self.probability_tolerance,
            rtol=0.0,
        ):
            raise MarketOddsValueError(
                f"{market}: model probabilities must sum to 1. "
                f"Received {probability_total:.12f}."
            )

        return validated_odds, validated_probabilities

    def analyze(
        self,
        bookmaker_odds: dict[str, dict[str, Any]],
        model_probabilities: dict[str, dict[str, Any]],
    ) -> MarketValueAssessmentResult:
        if not isinstance(bookmaker_odds, dict) or not bookmaker_odds:
            raise MarketOddsValueError(
                "bookmaker_odds must be a non-empty dictionary."
            )

        if not isinstance(model_probabilities, dict) or not model_probabilities:
            raise MarketOddsValueError(
                "model_probabilities must be a non-empty dictionary."
            )

        if set(bookmaker_odds) != set(model_probabilities):
            raise MarketOddsValueError(
                "Bookmaker and model market names must match exactly."
            )

        assessments: dict[str, dict[str, MarketOutcomeValue]] = {}
        market_overrounds: dict[str, float] = {}
        warnings: list[str] = []

        for raw_market in bookmaker_odds:
            market = self._validate_market_name(
                raw_market, "market name"
            )

            odds, probabilities = self._validate_market_data(
                market,
                bookmaker_odds[raw_market],
                model_probabilities[raw_market],
            )

            raw_implied = {
                outcome: 1.0 / decimal_odds
                for outcome, decimal_odds in odds.items()
            }

            implied_total = sum(raw_implied.values())

            if not np.isfinite(implied_total) or implied_total <= 0:
                raise MarketOddsValueError(
                    f"{market}: invalid implied probability total."
                )

            adjusted_implied = {
                outcome: probability / implied_total
                for outcome, probability in raw_implied.items()
            }

            overround = implied_total - 1.0
            market_overrounds[market] = overround

            if overround < 0:
                warnings.append(
                    f"{market}: bookmaker prices imply an underround."
                )

            market_assessments: dict[str, MarketOutcomeValue] = {}

            for outcome, decimal_odds in odds.items():
                model_probability = probabilities[outcome]
                raw_probability = raw_implied[outcome]
                adjusted_probability = adjusted_implied[outcome]

                probability_edge = (
                    model_probability - adjusted_probability
                )

                expected_value = (
                    model_probability * decimal_odds
                ) - 1.0

                if (
                    probability_edge >= self.minimum_probability_edge
                    and expected_value >= self.minimum_expected_value
                ):
                    value_status = "positive"
                elif probability_edge < 0 or expected_value < 0:
                    value_status = "negative"
                else:
                    value_status = "neutral"

                market_assessments[outcome] = MarketOutcomeValue(
                    market=market,
                    outcome=outcome,
                    decimal_odds=decimal_odds,
                    model_probability=model_probability,
                    raw_implied_probability=raw_probability,
                    adjusted_implied_probability=adjusted_probability,
                    probability_edge=probability_edge,
                    expected_value=expected_value,
                    value_status=value_status,
                )

            assessments[market] = market_assessments

        return MarketValueAssessmentResult(
            assessments=assessments,
            market_overrounds=market_overrounds,
            warnings=warnings,
        )
