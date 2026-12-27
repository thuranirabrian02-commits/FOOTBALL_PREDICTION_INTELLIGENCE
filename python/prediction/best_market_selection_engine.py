
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import math


class BestMarketSelectionError(ValueError):
    """Raised when best-market selection input or configuration is invalid."""


@dataclass
class MarketSelectionCandidate:
    market: str
    outcome: str
    decimal_odds: float
    model_probability: float
    probability_edge: float
    expected_value: float
    confidence_score: float
    confidence_level: str
    historical_matches: int
    model_disagreement: float
    screening_status: str
    selection_status: str
    rank: int | None
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BestMarketSelectionResult:
    selected: MarketSelectionCandidate | None
    candidates: list[MarketSelectionCandidate]
    candidate_count: int
    eligible_count: int
    rejected_count: int
    status: str
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "selected": (
                self.selected.summary() if self.selected is not None else None
            ),
            "candidates": [item.summary() for item in self.candidates],
            "candidate_count": self.candidate_count,
            "eligible_count": self.eligible_count,
            "rejected_count": self.rejected_count,
            "status": self.status,
            "warnings": list(self.warnings),
        }


class BestMarketSelectionEngine:
    """
    Selects the strongest screened betting opportunity for one fixture.

    This engine does not calculate probabilities, fetch odds, or place bets.
    It consumes the output of BettingOpportunityScreeningEngine.

    Ranking priority:
        1. Expected value
        2. Confidence score
        3. Probability edge
        4. Model probability
        5. Lower model disagreement
        6. Deterministic market/outcome ordering

    Only opportunities marked QUALIFIED by the screening engine can
    become eligible for selection.
    """

    def __init__(
        self,
        *,
        minimum_expected_value: float = 0.02,
        minimum_probability_edge: float = 0.02,
        minimum_confidence_score: float = 0.55,
        minimum_model_probability: float = 0.0,
        maximum_model_disagreement: float = 0.15,
        maximum_selections: int = 1,
    ) -> None:
        self.minimum_expected_value = float(minimum_expected_value)
        self.minimum_probability_edge = float(minimum_probability_edge)
        self.minimum_confidence_score = float(minimum_confidence_score)
        self.minimum_model_probability = float(minimum_model_probability)
        self.maximum_model_disagreement = float(maximum_model_disagreement)
        self.maximum_selections = maximum_selections

        thresholds = {
            "minimum_expected_value": self.minimum_expected_value,
            "minimum_probability_edge": self.minimum_probability_edge,
            "minimum_confidence_score": self.minimum_confidence_score,
            "minimum_model_probability": self.minimum_model_probability,
            "maximum_model_disagreement": self.maximum_model_disagreement,
        }

        for name, value in thresholds.items():
            if not math.isfinite(value):
                raise BestMarketSelectionError(
                    f"{name} must be finite."
                )

        if self.minimum_expected_value < 0:
            raise BestMarketSelectionError(
                "minimum_expected_value must be non-negative."
            )

        if self.minimum_probability_edge < 0:
            raise BestMarketSelectionError(
                "minimum_probability_edge must be non-negative."
            )

        for name in (
            "minimum_confidence_score",
            "minimum_model_probability",
            "maximum_model_disagreement",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise BestMarketSelectionError(
                    f"{name} must be between 0 and 1."
                )

        if (
            isinstance(self.maximum_selections, bool)
            or not isinstance(self.maximum_selections, int)
            or self.maximum_selections != 1
        ):
            raise BestMarketSelectionError(
                "maximum_selections must be exactly 1. "
                "This engine selects one best market per fixture."
            )

    @staticmethod
    def _number(
        opportunity: Any,
        field_name: str,
        market: str,
        outcome: str,
    ) -> float:
        value = getattr(opportunity, field_name, None)

        if isinstance(value, bool):
            raise BestMarketSelectionError(
                f"{market}/{outcome}: {field_name} must be numeric."
            )

        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise BestMarketSelectionError(
                f"{market}/{outcome}: {field_name} must be numeric."
            ) from exc

        if not math.isfinite(number):
            raise BestMarketSelectionError(
                f"{market}/{outcome}: {field_name} must be finite."
            )

        return number

    @staticmethod
    def _text(
        opportunity: Any,
        field_name: str,
        market: str,
        outcome: str,
    ) -> str:
        value = getattr(opportunity, field_name, None)

        if not isinstance(value, str) or not value.strip():
            raise BestMarketSelectionError(
                f"{market}/{outcome}: {field_name} must be non-empty text."
            )

        return value.strip()

    @staticmethod
    def _historical_matches(
        opportunity: Any,
        market: str,
        outcome: str,
    ) -> int:
        value = getattr(opportunity, "historical_matches", None)

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise BestMarketSelectionError(
                f"{market}/{outcome}: historical_matches must be "
                "a non-negative integer."
            )

        return value

    def analyze(self, screening_result: Any) -> BestMarketSelectionResult:
        """
        Select one best market from a fixture's screening result.

        Expected input:
            BettingOpportunityScreeningResult

        Its opportunities structure must be:
            opportunities[market][outcome] = BettingOpportunity
        """
        opportunities = getattr(screening_result, "opportunities", None)

        if not isinstance(opportunities, dict):
            raise BestMarketSelectionError(
                "screening_result must contain an opportunities dictionary."
            )

        candidates: list[MarketSelectionCandidate] = []
        warnings: list[str] = []

        for market_key, outcomes in opportunities.items():
            if not isinstance(market_key, str) or not market_key.strip():
                raise BestMarketSelectionError(
                    "Every market name must be non-empty text."
                )

            if not isinstance(outcomes, dict):
                raise BestMarketSelectionError(
                    f"{market_key}: outcomes must be a dictionary."
                )

            for outcome_key, opportunity in outcomes.items():
                if not isinstance(outcome_key, str) or not outcome_key.strip():
                    raise BestMarketSelectionError(
                        f"{market_key}: every outcome name must be non-empty text."
                    )

                market = self._text(
                    opportunity, "market", market_key, outcome_key
                )
                outcome = self._text(
                    opportunity, "outcome", market_key, outcome_key
                )

                if market != market_key.strip() or outcome != outcome_key.strip():
                    raise BestMarketSelectionError(
                        f"{market_key}/{outcome_key}: opportunity identity "
                        "does not match its dictionary location."
                    )

                decimal_odds = self._number(
                    opportunity, "decimal_odds", market, outcome
                )
                model_probability = self._number(
                    opportunity, "model_probability", market, outcome
                )
                probability_edge = self._number(
                    opportunity, "probability_edge", market, outcome
                )
                expected_value = self._number(
                    opportunity, "expected_value", market, outcome
                )
                confidence_score = self._number(
                    opportunity, "confidence_score", market, outcome
                )
                model_disagreement = self._number(
                    opportunity, "model_disagreement", market, outcome
                )

                confidence_level = self._text(
                    opportunity, "confidence_level", market, outcome
                )
                screening_status = self._text(
                    opportunity, "status", market, outcome
                ).upper()
                historical_matches = self._historical_matches(
                    opportunity, market, outcome
                )

                if decimal_odds <= 1:
                    raise BestMarketSelectionError(
                        f"{market}/{outcome}: decimal_odds must be greater than 1."
                    )

                for name, value in (
                    ("model_probability", model_probability),
                    ("confidence_score", confidence_score),
                    ("model_disagreement", model_disagreement),
                ):
                    if not 0 <= value <= 1:
                        raise BestMarketSelectionError(
                            f"{market}/{outcome}: {name} must be between 0 and 1."
                        )

                reasons: list[str] = []

                if screening_status != "QUALIFIED":
                    reasons.append(
                        "Opportunity was not QUALIFIED by the screening engine."
                    )

                if expected_value <= 0:
                    reasons.append("Expected value is not positive.")
                elif expected_value < self.minimum_expected_value:
                    reasons.append(
                        "Expected value is below the selection threshold."
                    )

                if probability_edge < self.minimum_probability_edge:
                    reasons.append(
                        "Probability edge is below the selection threshold."
                    )

                if confidence_score < self.minimum_confidence_score:
                    reasons.append(
                        "Confidence score is below the selection threshold."
                    )

                if model_probability < self.minimum_model_probability:
                    reasons.append(
                        "Model probability is below the selection threshold."
                    )

                if model_disagreement > self.maximum_model_disagreement:
                    reasons.append(
                        "Model disagreement exceeds the permitted maximum."
                    )

                eligible = not reasons

                candidates.append(
                    MarketSelectionCandidate(
                        market=market,
                        outcome=outcome,
                        decimal_odds=decimal_odds,
                        model_probability=model_probability,
                        probability_edge=probability_edge,
                        expected_value=expected_value,
                        confidence_score=confidence_score,
                        confidence_level=confidence_level,
                        historical_matches=historical_matches,
                        model_disagreement=model_disagreement,
                        screening_status=screening_status,
                        selection_status=(
                            "ELIGIBLE" if eligible else "REJECTED"
                        ),
                        rank=None,
                        reasons=reasons,
                    )
                )

        eligible_candidates = [
            candidate
            for candidate in candidates
            if candidate.selection_status == "ELIGIBLE"
        ]

        eligible_candidates.sort(
            key=lambda item: (
                -item.expected_value,
                -item.confidence_score,
                -item.probability_edge,
                -item.model_probability,
                item.model_disagreement,
                item.market,
                item.outcome,
            )
        )

        for rank, candidate in enumerate(eligible_candidates, start=1):
            candidate.rank = rank

        selected = eligible_candidates[0] if eligible_candidates else None

        if selected is not None:
            selected.selection_status = "SELECTED"
            selected.reasons.append(
                "Ranked first among eligible markets for this fixture."
            )
            status = "SELECTED"
        else:
            status = "NO_SELECTION"
            warnings.append(
                "No market met all best-market selection requirements."
            )

        # Preserve deterministic display order: eligible markets first,
        # followed by rejected markets, with stable tie-breaking.
        candidates.sort(
            key=lambda item: (
                item.selection_status == "REJECTED",
                item.rank if item.rank is not None else math.inf,
                item.market,
                item.outcome,
            )
        )

        return BestMarketSelectionResult(
            selected=selected,
            candidates=candidates,
            candidate_count=len(candidates),
            eligible_count=len(eligible_candidates),
            rejected_count=len(candidates) - len(eligible_candidates),
            status=status,
            warnings=warnings,
        )
