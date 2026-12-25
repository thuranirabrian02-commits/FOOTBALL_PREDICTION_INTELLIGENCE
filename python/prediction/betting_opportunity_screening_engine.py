from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any


class BettingOpportunityScreeningError(ValueError):
    """Invalid input to the betting opportunity screening engine."""


@dataclass
class BettingOpportunity:
    market: str
    outcome: str
    decimal_odds: float
    model_probability: float
    probability_edge: float
    expected_value: float
    value_status: str
    confidence_level: str
    confidence_score: float | None
    historical_matches: int | None
    model_disagreement: float | None
    status: str
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BettingOpportunityScreeningResult:
    opportunities: dict[str, dict[str, BettingOpportunity]]
    qualified_count: int
    review_count: int
    rejected_count: int
    status: str
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "opportunities": {
                market: {
                    outcome: item.summary()
                    for outcome, item in outcomes.items()
                }
                for market, outcomes in self.opportunities.items()
            },
            "qualified_count": self.qualified_count,
            "review_count": self.review_count,
            "rejected_count": self.rejected_count,
            "status": self.status,
            "warnings": list(self.warnings),
        }


class BettingOpportunityScreeningEngine:
    """
    Screens existing market value assessments using uncertainty evidence.

    QUALIFIED means the supplied positive-value assessment passes these
    screening rules. REVIEW means evidence is missing or weak. REJECTED
    means the supplied value assessment is not positive.

    This engine does not fetch odds, create probabilities, place bets,
    or guarantee profitability.
    """

    CONFIDENCE_LEVELS = {"HIGH", "MEDIUM", "LOW", "INSUFFICIENT"}

    def __init__(
        self,
        *,
        minimum_historical_matches: int = 5,
        maximum_model_disagreement: float = 0.15,
        minimum_confidence_score: float = 0.55,
        require_uncertainty: bool = True,
    ) -> None:
        if (
            isinstance(minimum_historical_matches, bool)
            or not isinstance(minimum_historical_matches, int)
            or minimum_historical_matches < 1
        ):
            raise BettingOpportunityScreeningError(
                "minimum_historical_matches must be a positive integer."
            )
        self.maximum_model_disagreement = self._threshold(
            maximum_model_disagreement, "maximum_model_disagreement"
        )
        self.minimum_confidence_score = self._threshold(
            minimum_confidence_score, "minimum_confidence_score"
        )
        if not isinstance(require_uncertainty, bool):
            raise BettingOpportunityScreeningError(
                "require_uncertainty must be a boolean."
            )
        self.minimum_historical_matches = minimum_historical_matches
        self.require_uncertainty = require_uncertainty

    @staticmethod
    def _threshold(value: Any, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(float(value))
            or not 0 <= float(value) <= 1
        ):
            raise BettingOpportunityScreeningError(
                f"{name} must be finite and between 0 and 1."
            )
        return float(value)

    @staticmethod
    def _number(value: Any, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(float(value))
        ):
            raise BettingOpportunityScreeningError(
                f"{name} must be a finite number."
            )
        return float(value)

    def _validate_assessments(self, result: Any) -> dict[str, Any]:
        assessments = getattr(result, "assessments", None)
        if not isinstance(assessments, dict) or not assessments:
            raise BettingOpportunityScreeningError(
                "value_assessment must contain non-empty assessments."
            )
        for market, outcomes in assessments.items():
            if not isinstance(market, str) or not market.strip():
                raise BettingOpportunityScreeningError(
                    "Market names must be non-empty strings."
                )
            if not isinstance(outcomes, dict) or not outcomes:
                raise BettingOpportunityScreeningError(
                    f"{market} must contain at least one outcome."
                )
            for outcome, item in outcomes.items():
                if not isinstance(outcome, str) or not outcome.strip():
                    raise BettingOpportunityScreeningError(
                        f"{market} contains an invalid outcome name."
                    )
                for field_name in (
                    "decimal_odds", "model_probability",
                    "probability_edge", "expected_value",
                ):
                    self._number(
                        getattr(item, field_name, None),
                        f"{market}/{outcome} {field_name}",
                    )
                if getattr(item, "value_status", None) not in {
                    "positive", "neutral", "negative"
                }:
                    raise BettingOpportunityScreeningError(
                        f"{market}/{outcome} has an invalid value_status."
                    )
        return assessments

    def _get_uncertainty(
        self, uncertainty: Any, market: str, outcome: str
    ) -> tuple[str, float | None, int | None]:
        if uncertainty is None:
            return "UNAVAILABLE", None, None
        markets = getattr(uncertainty, "markets", None)
        if not isinstance(markets, dict):
            raise BettingOpportunityScreeningError(
                "uncertainty must contain a markets dictionary."
            )
        market_result = markets.get(market)
        outcome_results = getattr(market_result, "outcomes", None)
        if not isinstance(outcome_results, dict) or outcome not in outcome_results:
            return "UNAVAILABLE", None, None
        item = outcome_results[outcome]
        level = getattr(item, "confidence_level", None)
        if level not in self.CONFIDENCE_LEVELS:
            raise BettingOpportunityScreeningError(
                f"{market}/{outcome} has an invalid confidence_level."
            )
        score = getattr(item, "confidence_score", None)
        if score is not None:
            score = self._threshold(score, f"{market}/{outcome} confidence_score")
        matches = getattr(item, "minimum_historical_matches", None)
        if matches is not None and (
            isinstance(matches, bool)
            or not isinstance(matches, int)
            or matches < 0
        ):
            raise BettingOpportunityScreeningError(
                f"{market}/{outcome} historical match count is invalid."
            )
        return level, score, matches

    def _get_disagreement(
        self, explanation: Any, market: str, outcome: str
    ) -> float | None:
        if explanation is None:
            return None
        comparisons = getattr(explanation, "market_comparisons", None)
        if not isinstance(comparisons, dict):
            raise BettingOpportunityScreeningError(
                "explanation must contain market_comparisons."
            )
        comparison = comparisons.get(f"{market}.{outcome}")
        if comparison is None:
            return None
        disagreement = self._threshold(
            getattr(comparison, "disagreement", None),
            f"{market}/{outcome} disagreement",
        )
        return disagreement

    def _screen(
        self, market: str, outcome: str, value: Any,
        uncertainty: Any, explanation: Any,
    ) -> BettingOpportunity:
        level, score, matches = self._get_uncertainty(
            uncertainty, market, outcome
        )
        disagreement = self._get_disagreement(
            explanation, market, outcome
        )
        edge = float(value.probability_edge)
        ev = float(value.expected_value)
        reasons: list[str] = []

        if value.value_status != "positive" or edge <= 0 or ev <= 0:
            status = "REJECTED"
            reasons.append(
                "The bookmaker value assessment is not positive."
            )
        else:
            status = "QUALIFIED"

        if level == "UNAVAILABLE":
            reasons.append("Uncertainty evidence is unavailable.")
            if status == "QUALIFIED" and self.require_uncertainty:
                status = "REVIEW"
        elif level in {"LOW", "INSUFFICIENT"}:
            reasons.append(f"Uncertainty confidence is {level.lower()}.")
            if status == "QUALIFIED":
                status = "REVIEW"

        if score is not None and score < self.minimum_confidence_score:
            reasons.append("Confidence score is below the configured minimum.")
            if status == "QUALIFIED":
                status = "REVIEW"

        if matches is not None and matches < self.minimum_historical_matches:
            reasons.append("Historical sample is below the configured minimum.")
            if status == "QUALIFIED":
                status = "REVIEW"

        if disagreement is not None and disagreement > self.maximum_model_disagreement:
            reasons.append("Model disagreement exceeds the configured maximum.")
            if status == "QUALIFIED":
                status = "REVIEW"

        if disagreement is None and explanation is not None:
            reasons.append("No cross-model comparison was available.")

        if not reasons:
            reasons.append(
                "Positive value passed the configured evidence screening rules."
            )

        return BettingOpportunity(
            market=market,
            outcome=outcome,
            decimal_odds=float(value.decimal_odds),
            model_probability=float(value.model_probability),
            probability_edge=edge,
            expected_value=ev,
            value_status=value.value_status,
            confidence_level=level,
            confidence_score=score,
            historical_matches=matches,
            model_disagreement=disagreement,
            status=status,
            reasons=reasons,
        )

    def analyze(
        self,
        value_assessment: Any,
        uncertainty: Any | None,
        explanation: Any | None = None,
    ) -> BettingOpportunityScreeningResult:
        assessments = self._validate_assessments(value_assessment)
        warnings = []
        if uncertainty is None and self.require_uncertainty:
            warnings.append(
                "Uncertainty assessment is missing; positive-value outcomes cannot qualify."
            )

        opportunities: dict[str, dict[str, BettingOpportunity]] = {}
        qualified = review = rejected = 0
        for market, outcomes in assessments.items():
            opportunities[market] = {}
            for outcome, value in outcomes.items():
                item = self._screen(
                    market, outcome, value, uncertainty, explanation
                )
                opportunities[market][outcome] = item
                if item.status == "QUALIFIED":
                    qualified += 1
                elif item.status == "REVIEW":
                    review += 1
                else:
                    rejected += 1

        if qualified:
            status = "OPPORTUNITIES_FOUND"
        elif review:
            status = "REVIEW_REQUIRED"
        else:
            status = "NO_QUALIFIED_OPPORTUNITIES"

        return BettingOpportunityScreeningResult(
            opportunities=opportunities,
            qualified_count=qualified,
            review_count=review,
            rejected_count=rejected,
            status=status,
            warnings=warnings,
        )
