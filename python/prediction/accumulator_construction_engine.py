
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
from typing import Any, Optional


class AccumulatorConstructionError(ValueError):
    """Raised when accumulator construction input is invalid."""


@dataclass(frozen=True)
class AccumulatorLegCandidate:
    fixture_id: str
    market: str
    outcome: str
    decimal_odds: float
    model_probability: float
    status: str


@dataclass
class ConstructedAccumulator:
    legs: list[AccumulatorLegCandidate]
    combined_odds: float
    joint_probability: Optional[float]
    expected_value: Optional[float]
    status: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class AccumulatorConstructionResult:
    accumulators: list[ConstructedAccumulator]
    candidate_count: int
    valid_count: int
    review_count: int
    rejected_count: int
    status: str
    warnings: list[str] = field(default_factory=list)


class AccumulatorConstructionEngine:
    """
    Constructs and validates accumulator candidates.

    This engine does not fetch odds or place bets.

    A joint probability must be supplied explicitly. It is never inferred
    by multiplying individual probabilities because that would assume
    independence between selections.
    """

    def __init__(
        self,
        *,
        minimum_legs: int = 2,
        maximum_legs: int = 4,
        minimum_combined_odds: float = 2.50,
        maximum_combined_odds: float = 3.00,
        maximum_accumulators: int = 10,
    ) -> None:
        if (
            isinstance(minimum_legs, bool)
            or not isinstance(minimum_legs, int)
            or minimum_legs < 2
        ):
            raise AccumulatorConstructionError(
                "minimum_legs must be an integer of at least 2."
            )

        if (
            isinstance(maximum_legs, bool)
            or not isinstance(maximum_legs, int)
            or maximum_legs < minimum_legs
        ):
            raise AccumulatorConstructionError(
                "maximum_legs must be an integer >= minimum_legs."
            )

        self._validate_positive_number(
            minimum_combined_odds, "minimum_combined_odds"
        )
        self._validate_positive_number(
            maximum_combined_odds, "maximum_combined_odds"
        )

        if minimum_combined_odds >= maximum_combined_odds:
            raise AccumulatorConstructionError(
                "minimum_combined_odds must be below maximum_combined_odds."
            )

        if (
            isinstance(maximum_accumulators, bool)
            or not isinstance(maximum_accumulators, int)
            or maximum_accumulators < 1
        ):
            raise AccumulatorConstructionError(
                "maximum_accumulators must be a positive integer."
            )

        self.minimum_legs = minimum_legs
        self.maximum_legs = maximum_legs
        self.minimum_combined_odds = float(minimum_combined_odds)
        self.maximum_combined_odds = float(maximum_combined_odds)
        self.maximum_accumulators = maximum_accumulators

    @staticmethod
    def _validate_positive_number(value: Any, name: str) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise AccumulatorConstructionError(
                f"{name} must be a finite positive number."
            )

    @staticmethod
    def _read(source: Any, name: str, default: Any = None) -> Any:
        if isinstance(source, dict):
            return source.get(name, default)
        return getattr(source, name, default)

    def _normalise_candidates(
        self,
        opportunities: list[Any],
    ) -> tuple[list[AccumulatorLegCandidate], list[str], int]:
        candidates: list[AccumulatorLegCandidate] = []
        warnings: list[str] = []
        rejected = 0

        if not isinstance(opportunities, list):
            raise AccumulatorConstructionError(
                "opportunities must be a list."
            )

        seen: set[tuple[str, str, str]] = set()

        for index, opportunity in enumerate(opportunities):
            status = str(
                self._read(opportunity, "status", "")
            ).upper()

            if status != "QUALIFIED":
                rejected += 1
                warnings.append(
                    f"Opportunity {index} excluded: status is not QUALIFIED."
                )
                continue

            fixture_id = self._read(opportunity, "fixture_id")
            market = self._read(opportunity, "market")
            outcome = self._read(opportunity, "outcome")
            odds = self._read(opportunity, "decimal_odds")
            probability = self._read(
                opportunity, "model_probability"
            )

            if not all(
                isinstance(value, str) and value.strip()
                for value in (fixture_id, market, outcome)
            ):
                rejected += 1
                warnings.append(
                    f"Opportunity {index} excluded: missing fixture, "
                    "market or outcome identity."
                )
                continue

            if (
                isinstance(odds, bool)
                or not isinstance(odds, (int, float))
                or not math.isfinite(odds)
                or odds <= 1
            ):
                rejected += 1
                warnings.append(
                    f"Opportunity {index} excluded: invalid decimal odds."
                )
                continue

            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not math.isfinite(probability)
                or not 0 < probability < 1
            ):
                rejected += 1
                warnings.append(
                    f"Opportunity {index} excluded: invalid probability."
                )
                continue

            identity = (
                fixture_id.strip(),
                market.strip(),
                outcome.strip(),
            )

            if identity in seen:
                rejected += 1
                warnings.append(
                    f"Duplicate opportunity excluded: {identity}."
                )
                continue

            seen.add(identity)

            candidates.append(
                AccumulatorLegCandidate(
                    fixture_id=identity[0],
                    market=identity[1],
                    outcome=identity[2],
                    decimal_odds=float(odds),
                    model_probability=float(probability),
                    status=status,
                )
            )

        return candidates, warnings, rejected

    @staticmethod
    def _validate_joint_probability(
        joint_probability: Any,
    ) -> Optional[float]:
        if joint_probability is None:
            return None

        if (
            isinstance(joint_probability, bool)
            or not isinstance(joint_probability, (int, float))
            or not math.isfinite(joint_probability)
            or not 0 < joint_probability <= 1
        ):
            raise AccumulatorConstructionError(
                "joint_probability must be None or a finite number "
                "in the interval (0, 1]."
            )

        return float(joint_probability)

    def analyze(
        self,
        opportunities: list[Any],
        *,
        joint_probabilities: Optional[dict[tuple, float]] = None,
    ) -> AccumulatorConstructionResult:
        candidates, warnings, rejected = self._normalise_candidates(
            opportunities
        )

        if joint_probabilities is None:
            joint_probabilities = {}

        if not isinstance(joint_probabilities, dict):
            raise AccumulatorConstructionError(
                "joint_probabilities must be a dictionary."
            )

        accumulators: list[ConstructedAccumulator] = []
        review_count = 0
        valid_count = 0

        for leg_count in range(
            self.minimum_legs,
            min(self.maximum_legs, len(candidates)) + 1,
        ):
            for selected_legs in combinations(candidates, leg_count):
                if len(accumulators) >= self.maximum_accumulators:
                    break

                fixture_ids = [
                    leg.fixture_id for leg in selected_legs
                ]

                if len(set(fixture_ids)) != len(fixture_ids):
                    rejected += 1
                    continue

                combined_odds = math.prod(
                    leg.decimal_odds for leg in selected_legs
                )

                if not (
                    self.minimum_combined_odds
                    <= combined_odds
                    <= self.maximum_combined_odds
                ):
                    rejected += 1
                    continue

                identity = tuple(
                    (
                        leg.fixture_id,
                        leg.market,
                        leg.outcome,
                    )
                    for leg in selected_legs
                )

                raw_joint_probability = joint_probabilities.get(
                    identity
                )

                joint_probability = (
                    self._validate_joint_probability(
                        raw_joint_probability
                    )
                )

                if joint_probability is None:
                    review_count += 1
                    accumulators.append(
                        ConstructedAccumulator(
                            legs=list(selected_legs),
                            combined_odds=combined_odds,
                            joint_probability=None,
                            expected_value=None,
                            status="REVIEW",
                            reasons=[
                                "Reliable joint probability is unavailable.",
                                "Individual probabilities must not be "
                                "multiplied under an independence assumption.",
                            ],
                        )
                    )
                    continue

                expected_value = (
                    joint_probability * combined_odds
                ) - 1.0

                accumulators.append(
                    ConstructedAccumulator(
                        legs=list(selected_legs),
                        combined_odds=combined_odds,
                        joint_probability=joint_probability,
                        expected_value=expected_value,
                        status="VALIDATED",
                        reasons=[
                            "Combined odds are within the configured range.",
                            "All legs are QUALIFIED.",
                            "An explicit joint probability was supplied.",
                        ],
                    )
                )
                valid_count += 1

            if len(accumulators) >= self.maximum_accumulators:
                break

        if not candidates:
            status = "NO_CANDIDATES"
        elif valid_count:
            status = (
                "VALIDATED_WITH_REVIEWS"
                if review_count or rejected
                else "VALIDATED"
            )
        elif review_count:
            status = "REVIEW_REQUIRED"
        else:
            status = "NO_VALID_ACCUMULATORS"

        return AccumulatorConstructionResult(
            accumulators=accumulators,
            candidate_count=len(candidates),
            valid_count=valid_count,
            review_count=review_count,
            rejected_count=rejected,
            status=status,
            warnings=warnings,
        )
