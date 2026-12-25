
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


class AccumulatorEvaluationError(ValueError):
    """Raised when accumulator inputs are invalid."""


@dataclass
class AccumulatorLeg:
    market: str
    outcome: str
    decimal_odds: float
    model_probability: float

    def summary(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AccumulatorEvaluationResult:
    legs: list[AccumulatorLeg]
    combined_odds: float
    independent_probability_estimate: float
    joint_probability: float
    correlation_adjustment: float
    expected_value: float
    expected_return_per_unit: float
    target_minimum_odds: float
    target_maximum_odds: float
    meets_target_odds: bool
    value_status: str
    correlation_status: str
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "legs": [leg.summary() for leg in self.legs],
            "combined_odds": self.combined_odds,
            "independent_probability_estimate": (
                self.independent_probability_estimate
            ),
            "joint_probability": self.joint_probability,
            "correlation_adjustment": self.correlation_adjustment,
            "expected_value": self.expected_value,
            "expected_return_per_unit": self.expected_return_per_unit,
            "target_minimum_odds": self.target_minimum_odds,
            "target_maximum_odds": self.target_maximum_odds,
            "meets_target_odds": self.meets_target_odds,
            "value_status": self.value_status,
            "correlation_status": self.correlation_status,
            "warnings": list(self.warnings),
        }


class AccumulatorEvaluationEngine:
    """
    Evaluates an accumulator using an explicitly supplied joint probability.

    The product of individual probabilities is calculated only as an
    independence benchmark. It is never substituted for joint_probability.

    Expected value per unit stake:
        EV = joint_probability * combined_decimal_odds - 1

    Expected return per unit stake:
        Return = joint_probability * combined_decimal_odds
    """

    def __init__(
        self,
        *,
        target_minimum_odds: float = 2.50,
        target_maximum_odds: float = 3.00,
        minimum_expected_value: float = 0.02,
        probability_tolerance: float = 1e-9,
    ) -> None:
        self.target_minimum_odds = float(target_minimum_odds)
        self.target_maximum_odds = float(target_maximum_odds)
        self.minimum_expected_value = float(minimum_expected_value)
        self.probability_tolerance = float(probability_tolerance)

        numeric_values = (
            self.target_minimum_odds,
            self.target_maximum_odds,
            self.minimum_expected_value,
            self.probability_tolerance,
        )

        if not all(np.isfinite(value) for value in numeric_values):
            raise AccumulatorEvaluationError(
                "All configuration values must be finite."
            )

        if self.target_minimum_odds <= 1:
            raise AccumulatorEvaluationError(
                "target_minimum_odds must be greater than 1."
            )

        if self.target_maximum_odds < self.target_minimum_odds:
            raise AccumulatorEvaluationError(
                "target_maximum_odds must be at least target_minimum_odds."
            )

        if self.minimum_expected_value < 0:
            raise AccumulatorEvaluationError(
                "minimum_expected_value must be non-negative."
            )

        if self.probability_tolerance <= 0:
            raise AccumulatorEvaluationError(
                "probability_tolerance must be positive."
            )

    @staticmethod
    def _validate_probability(value: Any, name: str) -> float:
        try:
            probability = float(value)
        except (TypeError, ValueError) as exc:
            raise AccumulatorEvaluationError(
                f"{name} must be numeric."
            ) from exc

        if (
            not np.isfinite(probability)
            or probability < 0
            or probability > 1
        ):
            raise AccumulatorEvaluationError(
                f"{name} must be finite and between 0 and 1."
            )

        return probability

    @staticmethod
    def _validate_text(value: Any, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise AccumulatorEvaluationError(
                f"{name} must be a non-empty string."
            )

        return value.strip()

    def _validate_legs(
        self,
        legs: list[dict[str, Any]],
    ) -> tuple[list[AccumulatorLeg], float, float]:
        if not isinstance(legs, list) or len(legs) < 2:
            raise AccumulatorEvaluationError(
                "An accumulator must contain at least two legs."
            )

        validated_legs: list[AccumulatorLeg] = []
        combined_odds = 1.0
        independent_probability = 1.0
        seen_selections: set[tuple[str, str]] = set()

        for index, item in enumerate(legs):
            if not isinstance(item, dict):
                raise AccumulatorEvaluationError(
                    f"Leg {index} must be a dictionary."
                )

            market = self._validate_text(
                item.get("market"), f"Leg {index} market"
            )
            outcome = self._validate_text(
                item.get("outcome"), f"Leg {index} outcome"
            )

            selection_key = (market, outcome)

            if selection_key in seen_selections:
                raise AccumulatorEvaluationError(
                    f"Duplicate selection detected: {market}/{outcome}."
                )

            seen_selections.add(selection_key)

            try:
                odds = float(item.get("decimal_odds"))
            except (TypeError, ValueError) as exc:
                raise AccumulatorEvaluationError(
                    f"Leg {index} decimal_odds must be numeric."
                ) from exc

            if not np.isfinite(odds) or odds <= 1:
                raise AccumulatorEvaluationError(
                    f"Leg {index} decimal_odds must be finite and greater than 1."
                )

            probability = self._validate_probability(
                item.get("model_probability"),
                f"Leg {index} model_probability",
            )

            validated_legs.append(
                AccumulatorLeg(
                    market=market,
                    outcome=outcome,
                    decimal_odds=odds,
                    model_probability=probability,
                )
            )

            combined_odds *= odds
            independent_probability *= probability

            if not np.isfinite(combined_odds):
                raise AccumulatorEvaluationError(
                    "Combined odds exceed the supported numeric range."
                )

        return (
            validated_legs,
            combined_odds,
            independent_probability,
        )

    def analyze(
        self,
        legs: list[dict[str, Any]],
        *,
        joint_probability: float,
    ) -> AccumulatorEvaluationResult:
        validated_joint_probability = self._validate_probability(
            joint_probability,
            "joint_probability",
        )

        (
            validated_legs,
            combined_odds,
            independent_probability,
        ) = self._validate_legs(legs)

        if (
            validated_joint_probability
            > independent_probability + self.probability_tolerance
        ):
            correlation_status = "positive"
        elif (
            validated_joint_probability
            < independent_probability - self.probability_tolerance
        ):
            correlation_status = "negative"
        else:
            correlation_status = "approximately_independent"

        if independent_probability > 0:
            correlation_adjustment = (
                validated_joint_probability / independent_probability
            )
        elif validated_joint_probability == 0:
            correlation_adjustment = 1.0
        else:
            raise AccumulatorEvaluationError(
                "Joint probability cannot be positive when an individual "
                "leg probability is zero."
            )

        expected_return = validated_joint_probability * combined_odds
        expected_value = expected_return - 1.0

        meets_target = (
            self.target_minimum_odds
            <= combined_odds
            <= self.target_maximum_odds
        )

        if expected_value >= self.minimum_expected_value:
            value_status = "positive"
        elif expected_value < 0:
            value_status = "negative"
        else:
            value_status = "neutral"

        warnings: list[str] = []

        if not meets_target:
            warnings.append(
                "Combined odds are outside the configured target range."
            )

        if validated_joint_probability == 0:
            warnings.append(
                "Joint probability is zero; the accumulator has no "
                "model-estimated chance of success."
            )

        return AccumulatorEvaluationResult(
            legs=validated_legs,
            combined_odds=combined_odds,
            independent_probability_estimate=independent_probability,
            joint_probability=validated_joint_probability,
            correlation_adjustment=correlation_adjustment,
            expected_value=expected_value,
            expected_return_per_unit=expected_return,
            target_minimum_odds=self.target_minimum_odds,
            target_maximum_odds=self.target_maximum_odds,
            meets_target_odds=meets_target,
            value_status=value_status,
            correlation_status=correlation_status,
            warnings=warnings,
        )
