
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class DailyBettingRiskControlError(ValueError):
    """Raised when daily betting risk inputs are invalid."""


@dataclass
class RiskControlledSelection:
    fixture_id: str
    market: str
    outcome: str
    expected_value: float
    confidence_score: float
    proposed_stake: float
    approved_stake: float
    status: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class DailyBettingRiskControlResult:
    selections: list[RiskControlledSelection]
    bankroll: float
    existing_daily_stake: float
    approved_daily_stake: float
    remaining_daily_allowance: float
    maximum_daily_allowance: float
    candidate_count: int
    approved_count: int
    restricted_count: int
    rejected_count: int
    status: str
    warnings: list[str] = field(default_factory=list)


class DailyBettingRiskControlEngine:
    """
    Controls the daily stake exposure of a selected betting portfolio.

    This engine does not calculate probabilities, select fixtures,
    fetch odds, place bets, or guarantee profitability.

    Existing daily stake must be supplied by the caller using
    confirmed betting records.
    """

    def __init__(
        self,
        *,
        maximum_daily_stake_percentage: float = 0.05,
        maximum_selections: int = 5,
        minimum_stake: float = 0.01,
    ) -> None:
        self.maximum_daily_stake_percentage = self._number(
            maximum_daily_stake_percentage,
            "maximum_daily_stake_percentage",
        )
        self.maximum_selections = self._integer(
            maximum_selections,
            "maximum_selections",
        )
        self.minimum_stake = self._number(
            minimum_stake,
            "minimum_stake",
        )

        if not 0 < self.maximum_daily_stake_percentage <= 1:
            raise DailyBettingRiskControlError(
                "maximum_daily_stake_percentage must be in (0, 1]."
            )

        if self.maximum_selections < 1:
            raise DailyBettingRiskControlError(
                "maximum_selections must be at least 1."
            )

        if self.minimum_stake <= 0:
            raise DailyBettingRiskControlError(
                "minimum_stake must be greater than zero."
            )

    @staticmethod
    def _number(value: Any, name: str) -> float:
        if isinstance(value, bool):
            raise DailyBettingRiskControlError(
                f"{name} must be numeric, not boolean."
            )

        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise DailyBettingRiskControlError(
                f"{name} must be numeric."
            ) from exc

        if result != result or result in (float("inf"), float("-inf")):
            raise DailyBettingRiskControlError(
                f"{name} must be finite."
            )

        return result

    @staticmethod
    def _integer(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise DailyBettingRiskControlError(
                f"{name} must be an integer."
            )
        return value

    @staticmethod
    def _field(item: Any, name: str, default: Any = None) -> Any:
        if isinstance(item, dict):
            return item.get(name, default)
        return getattr(item, name, default)

    def analyze(
        self,
        portfolio: Any,
        *,
        bankroll: float,
        existing_daily_stake: float = 0.0,
    ) -> DailyBettingRiskControlResult:
        bankroll = self._number(bankroll, "bankroll")
        existing_daily_stake = self._number(
            existing_daily_stake,
            "existing_daily_stake",
        )

        if bankroll <= 0:
            raise DailyBettingRiskControlError(
                "bankroll must be greater than zero."
            )

        if existing_daily_stake < 0:
            raise DailyBettingRiskControlError(
                "existing_daily_stake cannot be negative."
            )

        selections = self._field(portfolio, "selected")

        if selections is None:
            raise DailyBettingRiskControlError(
                "portfolio must contain a selected collection."
            )

        if not isinstance(selections, (list, tuple)):
            raise DailyBettingRiskControlError(
                "portfolio.selected must be a list or tuple."
            )

        maximum_allowance = (
            bankroll * self.maximum_daily_stake_percentage
        )
        remaining_allowance = max(
            0.0,
            maximum_allowance - existing_daily_stake,
        )

        results: list[RiskControlledSelection] = []
        seen: set[tuple[str, str, str]] = set()

        approved_total = 0.0
        approved_count = 0
        restricted_count = 0
        rejected_count = 0

        warnings = [
            "Existing daily exposure must come from confirmed betting records.",
            "This engine controls stake exposure; it does not estimate bet correlation.",
            "Recheck odds and selection validity before any manual placement.",
        ]

        for item in selections:
            fixture_id = self._field(item, "fixture_id")
            market = self._field(item, "market")
            outcome = self._field(item, "outcome")

            if not all(
                isinstance(value, str) and value.strip()
                for value in (fixture_id, market, outcome)
            ):
                raise DailyBettingRiskControlError(
                    "Every selection requires fixture_id, market, and outcome."
                )

            fixture_id = fixture_id.strip()
            market = market.strip()
            outcome = outcome.strip()

            expected_value = self._number(
                self._field(item, "expected_value"),
                "expected_value",
            )
            confidence = self._number(
                self._field(item, "confidence_score"),
                "confidence_score",
            )
            proposed_stake = self._number(
                self._field(item, "proposed_stake"),
                "proposed_stake",
            )

            if not 0 <= confidence <= 1:
                raise DailyBettingRiskControlError(
                    "confidence_score must be between 0 and 1."
                )

            if proposed_stake < 0:
                raise DailyBettingRiskControlError(
                    "proposed_stake cannot be negative."
                )

            key = (fixture_id, market, outcome)
            reasons: list[str] = []

            if key in seen:
                reasons.append("Duplicate selection.")
                results.append(
                    RiskControlledSelection(
                        fixture_id=fixture_id,
                        market=market,
                        outcome=outcome,
                        expected_value=expected_value,
                        confidence_score=confidence,
                        proposed_stake=proposed_stake,
                        approved_stake=0.0,
                        status="REJECTED",
                        reasons=reasons,
                    )
                )
                rejected_count += 1
                continue

            seen.add(key)

            if expected_value <= 0:
                reasons.append("Expected value is not positive.")

            if proposed_stake < self.minimum_stake:
                reasons.append("Proposed stake is below the minimum stake.")

            if approved_count >= self.maximum_selections:
                reasons.append("Maximum daily selection count reached.")

            if remaining_allowance <= 0:
                reasons.append("Daily stake allowance exhausted.")

            if reasons:
                results.append(
                    RiskControlledSelection(
                        fixture_id=fixture_id,
                        market=market,
                        outcome=outcome,
                        expected_value=expected_value,
                        confidence_score=confidence,
                        proposed_stake=proposed_stake,
                        approved_stake=0.0,
                        status="REJECTED",
                        reasons=reasons,
                    )
                )
                rejected_count += 1
                continue

            approved_stake = min(
                proposed_stake,
                remaining_allowance,
            )

            if approved_stake < self.minimum_stake:
                results.append(
                    RiskControlledSelection(
                        fixture_id=fixture_id,
                        market=market,
                        outcome=outcome,
                        expected_value=expected_value,
                        confidence_score=confidence,
                        proposed_stake=proposed_stake,
                        approved_stake=0.0,
                        status="REJECTED",
                        reasons=["Remaining allowance is below minimum stake."],
                    )
                )
                rejected_count += 1
                continue

            if approved_stake < proposed_stake:
                status = "RESTRICTED"
                reasons.append(
                    "Stake reduced to fit remaining daily allowance."
                )
                restricted_count += 1
            else:
                status = "APPROVED"
                approved_count += 1

            approved_total += approved_stake
            remaining_allowance = max(
                0.0,
                remaining_allowance - approved_stake,
            )

            results.append(
                RiskControlledSelection(
                    fixture_id=fixture_id,
                    market=market,
                    outcome=outcome,
                    expected_value=expected_value,
                    confidence_score=confidence,
                    proposed_stake=proposed_stake,
                    approved_stake=approved_stake,
                    status=status,
                    reasons=reasons,
                )
            )

            if status == "RESTRICTED":
                approved_count += 1

        if approved_count == 0:
            overall_status = "NO_BET"
        elif rejected_count or restricted_count:
            overall_status = "RESTRICTED"
        else:
            overall_status = "APPROVED"

        return DailyBettingRiskControlResult(
            selections=results,
            bankroll=bankroll,
            existing_daily_stake=existing_daily_stake,
            approved_daily_stake=approved_total,
            remaining_daily_allowance=remaining_allowance,
            maximum_daily_allowance=maximum_allowance,
            candidate_count=len(selections),
            approved_count=approved_count,
            restricted_count=restricted_count,
            rejected_count=rejected_count,
            status=overall_status,
            warnings=warnings,
        )
