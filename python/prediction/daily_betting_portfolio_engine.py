
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any


class DailyBettingPortfolioError(ValueError):
    """Raised when portfolio selection inputs are invalid."""


@dataclass
class PortfolioCandidate:
    fixture_id: str
    opportunity: Any


@dataclass
class PortfolioSelection:
    fixture_id: str
    market: str
    outcome: str
    decimal_odds: float
    model_probability: float
    probability_edge: float
    expected_value: float
    confidence_score: float
    rank: int
    status: str
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DailyBettingPortfolioResult:
    selected: list[PortfolioSelection]
    excluded: list[dict[str, Any]]
    candidate_count: int
    selected_count: int
    excluded_count: int
    status: str
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "selected": [
                item.summary() for item in self.selected
            ],
            "excluded": list(self.excluded),
            "candidate_count": self.candidate_count,
            "selected_count": self.selected_count,
            "excluded_count": self.excluded_count,
            "status": self.status,
            "warnings": list(self.warnings),
        }


class DailyBettingPortfolioEngine:
    """
    Builds a shortlist from screened betting opportunities.

    This engine:
    - accepts only QUALIFIED opportunities;
    - applies minimum expected-value and confidence thresholds;
    - ranks candidates deterministically;
    - removes duplicate selections;
    - limits selections per fixture;
    - limits the total number of selections.

    It does not calculate probabilities, fetch odds, calculate stakes,
    or place bets.
    """

    def __init__(
        self,
        *,
        maximum_selections: int = 5,
        maximum_selections_per_fixture: int = 1,
        minimum_expected_value: float = 0.02,
        minimum_confidence_score: float = 0.55,
        minimum_probability_edge: float = 0.02,
    ) -> None:

        if (
            isinstance(maximum_selections, bool)
            or not isinstance(maximum_selections, int)
            or maximum_selections < 1
        ):
            raise DailyBettingPortfolioError(
                "maximum_selections must be a positive integer."
            )

        if (
            isinstance(maximum_selections_per_fixture, bool)
            or not isinstance(maximum_selections_per_fixture, int)
            or maximum_selections_per_fixture < 1
        ):
            raise DailyBettingPortfolioError(
                "maximum_selections_per_fixture must be a "
                "positive integer."
            )

        self.maximum_selections = maximum_selections
        self.maximum_selections_per_fixture = (
            maximum_selections_per_fixture
        )

        self.minimum_expected_value = self._number(
            minimum_expected_value,
            "minimum_expected_value",
        )

        self.minimum_confidence_score = self._bounded(
            minimum_confidence_score,
            "minimum_confidence_score",
            0.0,
            1.0,
        )

        self.minimum_probability_edge = self._number(
            minimum_probability_edge,
            "minimum_probability_edge",
        )

        if self.minimum_expected_value < 0:
            raise DailyBettingPortfolioError(
                "minimum_expected_value cannot be negative."
            )

        if self.minimum_probability_edge < 0:
            raise DailyBettingPortfolioError(
                "minimum_probability_edge cannot be negative."
            )

    @staticmethod
    def _number(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise DailyBettingPortfolioError(
                f"{name} must be numeric."
            )

        result = float(value)

        if not isfinite(result):
            raise DailyBettingPortfolioError(
                f"{name} must be finite."
            )

        return result

    @classmethod
    def _bounded(
        cls,
        value: Any,
        name: str,
        minimum: float,
        maximum: float,
    ) -> float:

        result = cls._number(value, name)

        if result < minimum or result > maximum:
            raise DailyBettingPortfolioError(
                f"{name} must be between {minimum} and {maximum}."
            )

        return result

    @staticmethod
    def _get_candidate_fields(
        candidate: Any,
    ) -> tuple[str, Any]:

        fixture_id = getattr(
            candidate,
            "fixture_id",
            None,
        )

        opportunity = getattr(
            candidate,
            "opportunity",
            None,
        )

        if not isinstance(candidate, PortfolioCandidate):
            if isinstance(candidate, dict):
                fixture_id = candidate.get("fixture_id")
                opportunity = candidate.get("opportunity")

        if not isinstance(fixture_id, str) or not fixture_id.strip():
            raise DailyBettingPortfolioError(
                "Every candidate must have a non-empty fixture_id."
            )

        if opportunity is None:
            raise DailyBettingPortfolioError(
                f"Candidate {fixture_id!r} has no opportunity."
            )

        return fixture_id.strip(), opportunity

    def analyze(
        self,
        candidates: list[Any],
    ) -> DailyBettingPortfolioResult:

        if not isinstance(candidates, list):
            raise DailyBettingPortfolioError(
                "candidates must be a list."
            )

        prepared = []
        excluded = []
        seen = set()

        for index, candidate in enumerate(candidates):

            fixture_id, opportunity = (
                self._get_candidate_fields(candidate)
            )

            market = getattr(
                opportunity,
                "market",
                None,
            )

            outcome = getattr(
                opportunity,
                "outcome",
                None,
            )

            status = getattr(
                opportunity,
                "status",
                None,
            )

            if not isinstance(market, str) or not market.strip():
                raise DailyBettingPortfolioError(
                    f"Candidate {index} has an invalid market."
                )

            if not isinstance(outcome, str) or not outcome.strip():
                raise DailyBettingPortfolioError(
                    f"Candidate {index} has an invalid outcome."
                )

            selection_key = (
                fixture_id,
                market.strip(),
                outcome.strip(),
            )

            if selection_key in seen:
                excluded.append({
                    "fixture_id": fixture_id,
                    "market": market,
                    "outcome": outcome,
                    "reason": "Duplicate selection.",
                })
                continue

            seen.add(selection_key)

            if status != "QUALIFIED":
                excluded.append({
                    "fixture_id": fixture_id,
                    "market": market,
                    "outcome": outcome,
                    "reason": (
                        f"Opportunity status is {status!r}; "
                        "only QUALIFIED opportunities are eligible."
                    ),
                })
                continue

            odds = self._number(
                getattr(opportunity, "decimal_odds", None),
                "decimal_odds",
            )

            probability = self._bounded(
                getattr(opportunity, "model_probability", None),
                "model_probability",
                0.0,
                1.0,
            )

            probability_edge = self._number(
                getattr(opportunity, "probability_edge", None),
                "probability_edge",
            )

            expected_value = self._number(
                getattr(opportunity, "expected_value", None),
                "expected_value",
            )

            confidence = self._bounded(
                getattr(opportunity, "confidence_score", None),
                "confidence_score",
                0.0,
                1.0,
            )

            if odds <= 1:
                raise DailyBettingPortfolioError(
                    "Decimal odds must be greater than 1."
                )

            rejection_reasons = []

            if expected_value < self.minimum_expected_value:
                rejection_reasons.append(
                    "Expected value is below the minimum threshold."
                )

            if confidence < self.minimum_confidence_score:
                rejection_reasons.append(
                    "Confidence score is below the minimum threshold."
                )

            if probability_edge < self.minimum_probability_edge:
                rejection_reasons.append(
                    "Probability edge is below the minimum threshold."
                )

            if rejection_reasons:
                excluded.append({
                    "fixture_id": fixture_id,
                    "market": market,
                    "outcome": outcome,
                    "reason": " ".join(rejection_reasons),
                })
                continue

            prepared.append({
                "fixture_id": fixture_id,
                "market": market.strip(),
                "outcome": outcome.strip(),
                "decimal_odds": odds,
                "model_probability": probability,
                "probability_edge": probability_edge,
                "expected_value": expected_value,
                "confidence_score": confidence,
            })

        # Highest expected value first, then confidence, then edge.
        # The original position is the final deterministic tie-breaker.
        prepared.sort(
            key=lambda item: (
                -item["expected_value"],
                -item["confidence_score"],
                -item["probability_edge"],
                item["fixture_id"],
                item["market"],
                item["outcome"],
            )
        )

        selected = []
        fixture_counts: dict[str, int] = {}

        for item in prepared:

            if len(selected) >= self.maximum_selections:
                excluded.append({
                    "fixture_id": item["fixture_id"],
                    "market": item["market"],
                    "outcome": item["outcome"],
                    "reason": "Maximum daily selection count reached.",
                })
                continue

            fixture_id = item["fixture_id"]

            current_fixture_count = fixture_counts.get(
                fixture_id,
                0,
            )

            if (
                current_fixture_count
                >= self.maximum_selections_per_fixture
            ):
                excluded.append({
                    "fixture_id": fixture_id,
                    "market": item["market"],
                    "outcome": item["outcome"],
                    "reason": (
                        "Maximum selections for this fixture reached."
                    ),
                })
                continue

            rank = len(selected) + 1

            selected.append(
                PortfolioSelection(
                    fixture_id=fixture_id,
                    market=item["market"],
                    outcome=item["outcome"],
                    decimal_odds=item["decimal_odds"],
                    model_probability=item["model_probability"],
                    probability_edge=item["probability_edge"],
                    expected_value=item["expected_value"],
                    confidence_score=item["confidence_score"],
                    rank=rank,
                    status="SELECTED",
                    reasons=[
                        "Opportunity was QUALIFIED.",
                        "All configured minimum thresholds passed.",
                        "Selected according to expected-value ranking.",
                    ],
                )
            )

            fixture_counts[fixture_id] = (
                current_fixture_count + 1
            )

        return DailyBettingPortfolioResult(
            selected=selected,
            excluded=excluded,
            candidate_count=len(candidates),
            selected_count=len(selected),
            excluded_count=len(excluded),
            status=(
                "PORTFOLIO_READY"
                if selected
                else "NO_BET"
            ),
            warnings=[
                "Ranking does not guarantee that an opportunity "
                "will be profitable.",
                "This engine does not estimate cross-selection "
                "correlation or portfolio-level joint probability.",
                "Recheck odds and fixture information before betting.",
                "No bet is preferable to forcing a selection.",
            ],
        )
