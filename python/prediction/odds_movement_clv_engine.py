
"""Odds movement and closing-line value analysis.

This engine analyses historical odds observations. It does not fetch live odds,
place bets, or assume that odds movement guarantees predictive accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Any


class OddsMovementCLVError(ValueError):
    """Raised when odds movement input is invalid."""


@dataclass(frozen=True)
class OddsObservation:
    timestamp: datetime
    decimal_odds: float
    bookmaker: str
    observation_type: str = "OBSERVED"


@dataclass(frozen=True)
class SelectionCLVResult:
    fixture_id: str
    market: str
    outcome: str
    bookmaker: str
    opening_odds: float | None
    placed_odds: float | None
    closing_odds: float | None
    odds_observation_count: int
    absolute_movement: float | None
    percentage_movement: float | None
    clv: float | None
    clv_percentage: float | None
    status: str
    movement_direction: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class MarketCLVSummary:
    market: str
    selection_count: int
    measurable_clv_count: int
    positive_clv_count: int
    negative_clv_count: int
    break_even_clv_count: int
    average_clv: float | None
    average_clv_percentage: float | None
    positive_clv_rate: float | None


@dataclass(frozen=True)
class OddsMovementCLVSummary:
    selections: tuple[SelectionCLVResult, ...]
    market_summaries: dict[str, MarketCLVSummary]
    selection_count: int
    measurable_clv_count: int
    positive_clv_count: int
    negative_clv_count: int
    break_even_clv_count: int
    unavailable_clv_count: int
    average_clv: float | None
    average_clv_percentage: float | None
    positive_clv_rate: float | None
    status: str
    warnings: tuple[str, ...]


class OddsMovementCLVEngine:
    """Calculate odds movement and closing-line value."""

    OBSERVATION_TYPES = {
        "OPENING",
        "OBSERVED",
        "PLACED",
        "CLOSING",
    }

    def __init__(self, *, break_even_tolerance: float = 1e-12):
        if (
            not isinstance(break_even_tolerance, (int, float))
            or isinstance(break_even_tolerance, bool)
            or not isfinite(float(break_even_tolerance))
            or break_even_tolerance < 0
        ):
            raise OddsMovementCLVError(
                "break_even_tolerance must be a finite non-negative number."
            )

        self.break_even_tolerance = float(break_even_tolerance)

    @staticmethod
    def _read(item: Any, name: str, default: Any = None) -> Any:
        if isinstance(item, dict):
            return item.get(name, default)
        return getattr(item, name, default)

    @staticmethod
    def _validate_odds(value: Any, field: str) -> float:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not isfinite(float(value))
            or value <= 1
        ):
            raise OddsMovementCLVError(
                f"{field} must be a finite decimal odd greater than 1."
            )
        return float(value)

    @staticmethod
    def _validate_text(value: Any, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise OddsMovementCLVError(
                f"{field} must be a non-empty string."
            )
        return value.strip()

    @staticmethod
    def _validate_timestamp(value: Any) -> datetime:
        if not isinstance(value, datetime):
            raise OddsMovementCLVError(
                "Observation timestamp must be a datetime."
            )
        if value.tzinfo is None or value.utcoffset() is None:
            raise OddsMovementCLVError(
                "Observation timestamps must be timezone-aware."
            )
        return value

    def _normalise_observations(
        self,
        observations: list[Any],
        bookmaker: str,
    ) -> list[OddsObservation]:
        result = []

        for index, item in enumerate(observations):
            timestamp = self._validate_timestamp(
                self._read(item, "timestamp")
            )
            odds = self._validate_odds(
                self._read(item, "decimal_odds"),
                f"observations[{index}].decimal_odds",
            )

            source_bookmaker = self._validate_text(
                self._read(item, "bookmaker", bookmaker),
                f"observations[{index}].bookmaker",
            )

            if source_bookmaker != bookmaker:
                raise OddsMovementCLVError(
                    "All observations must use the same bookmaker."
                )

            observation_type = self._read(
                item, "observation_type", "OBSERVED"
            )

            if observation_type not in self.OBSERVATION_TYPES:
                raise OddsMovementCLVError(
                    f"Unsupported observation type: {observation_type}"
                )

            result.append(
                OddsObservation(
                    timestamp=timestamp,
                    decimal_odds=odds,
                    bookmaker=source_bookmaker,
                    observation_type=observation_type,
                )
            )

        result.sort(key=lambda observation: observation.timestamp)
        return result

    def _analyse_selection(self, item: Any) -> SelectionCLVResult:
        fixture_id = self._validate_text(
            self._read(item, "fixture_id"), "fixture_id"
        )
        market = self._validate_text(
            self._read(item, "market"), "market"
        )
        outcome = self._validate_text(
            self._read(item, "outcome"), "outcome"
        )
        bookmaker = self._validate_text(
            self._read(item, "bookmaker"), "bookmaker"
        )

        raw_observations = self._read(item, "observations", [])

        if not isinstance(raw_observations, list):
            raise OddsMovementCLVError(
                "observations must be a list."
            )

        observations = self._normalise_observations(
            raw_observations, bookmaker
        )

        reasons = []

        opening = next(
            (
                observation
                for observation in observations
                if observation.observation_type == "OPENING"
            ),
            observations[0] if observations else None,
        )

        placed = next(
            (
                observation
                for observation in observations
                if observation.observation_type == "PLACED"
            ),
            None,
        )

        closing = next(
            (
                observation
                for observation in reversed(observations)
                if observation.observation_type == "CLOSING"
            ),
            None,
        )

        opening_odds = opening.decimal_odds if opening else None
        placed_odds = placed.decimal_odds if placed else None
        closing_odds = closing.decimal_odds if closing else None

        if placed is None:
            reasons.append("Placed odds are unavailable.")

        if closing is None:
            reasons.append("Closing odds are unavailable.")

        absolute_movement = None
        percentage_movement = None

        if opening_odds is not None and closing_odds is not None:
            absolute_movement = closing_odds - opening_odds
            percentage_movement = (
                absolute_movement / opening_odds
            ) * 100

        clv = None
        clv_percentage = None

        if placed_odds is not None and closing_odds is not None:
            # Positive CLV means the placed price was better than
            # the closing price for the same selection.
            clv = (placed_odds / closing_odds) - 1.0
            clv_percentage = clv * 100

        if clv is None:
            status = "UNAVAILABLE"
            movement_direction = "UNKNOWN"
        elif clv > self.break_even_tolerance:
            status = "POSITIVE_CLV"
            movement_direction = "FAVOURED_SELECTION"
        elif clv < -self.break_even_tolerance:
            status = "NEGATIVE_CLV"
            movement_direction = "OPPOSED_SELECTION"
        else:
            status = "BREAK_EVEN_CLV"
            movement_direction = "NO_MATERIAL_MOVEMENT"

        return SelectionCLVResult(
            fixture_id=fixture_id,
            market=market,
            outcome=outcome,
            bookmaker=bookmaker,
            opening_odds=opening_odds,
            placed_odds=placed_odds,
            closing_odds=closing_odds,
            odds_observation_count=len(observations),
            absolute_movement=absolute_movement,
            percentage_movement=percentage_movement,
            clv=clv,
            clv_percentage=clv_percentage,
            status=status,
            movement_direction=movement_direction,
            reasons=tuple(reasons),
        )

    def _market_summary(
        self,
        market: str,
        selections: list[SelectionCLVResult],
    ) -> MarketCLVSummary:
        measurable = [
            item for item in selections if item.clv is not None
        ]

        positive = [
            item for item in measurable if item.status == "POSITIVE_CLV"
        ]
        negative = [
            item for item in measurable if item.status == "NEGATIVE_CLV"
        ]
        break_even = [
            item for item in measurable
            if item.status == "BREAK_EVEN_CLV"
        ]

        average_clv = (
            sum(item.clv for item in measurable) / len(measurable)
            if measurable else None
        )

        average_percentage = (
            sum(item.clv_percentage for item in measurable) / len(measurable)
            if measurable else None
        )

        positive_rate = (
            len(positive) / len(measurable)
            if measurable else None
        )

        return MarketCLVSummary(
            market=market,
            selection_count=len(selections),
            measurable_clv_count=len(measurable),
            positive_clv_count=len(positive),
            negative_clv_count=len(negative),
            break_even_clv_count=len(break_even),
            average_clv=average_clv,
            average_clv_percentage=average_percentage,
            positive_clv_rate=positive_rate,
        )

    def analyze(self, selections: list[Any]) -> OddsMovementCLVSummary:
        if not isinstance(selections, list):
            raise OddsMovementCLVError(
                "selections must be a list."
            )

        results = [
            self._analyse_selection(item)
            for item in selections
        ]

        keys = [
            (item.fixture_id, item.market, item.outcome, item.bookmaker)
            for item in results
        ]

        if len(keys) != len(set(keys)):
            raise OddsMovementCLVError(
                "Duplicate fixture, market, outcome and bookmaker selections."
            )

        market_groups: dict[str, list[SelectionCLVResult]] = {}

        for result in results:
            market_groups.setdefault(result.market, []).append(result)

        market_summaries = {
            market: self._market_summary(market, group)
            for market, group in market_groups.items()
        }

        measurable = [item for item in results if item.clv is not None]
        positive = [item for item in measurable if item.status == "POSITIVE_CLV"]
        negative = [item for item in measurable if item.status == "NEGATIVE_CLV"]
        break_even = [
            item for item in measurable
            if item.status == "BREAK_EVEN_CLV"
        ]

        average_clv = (
            sum(item.clv for item in measurable) / len(measurable)
            if measurable else None
        )

        average_percentage = (
            sum(item.clv_percentage for item in measurable) / len(measurable)
            if measurable else None
        )

        positive_rate = (
            len(positive) / len(measurable)
            if measurable else None
        )

        warnings = []

        if not results:
            warnings.append("No odds selections were supplied.")

        if len(measurable) < len(results):
            warnings.append(
                "Some selections do not have both placed and closing odds."
            )

        return OddsMovementCLVSummary(
            selections=tuple(results),
            market_summaries=market_summaries,
            selection_count=len(results),
            measurable_clv_count=len(measurable),
            positive_clv_count=len(positive),
            negative_clv_count=len(negative),
            break_even_clv_count=len(break_even),
            unavailable_clv_count=len(results) - len(measurable),
            average_clv=average_clv,
            average_clv_percentage=average_percentage,
            positive_clv_rate=positive_rate,
            status=(
                "ANALYSIS_AVAILABLE"
                if measurable else "NO_MEASURABLE_CLV"
            ),
            warnings=tuple(warnings),
        )
