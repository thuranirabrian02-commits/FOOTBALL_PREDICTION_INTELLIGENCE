
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class BetExecutionSettlementError(ValueError):
    """Raised when bet execution or settlement data is invalid."""


@dataclass
class BetRecord:
    bet_id: str
    fixture_id: str
    market: str
    outcome: str
    status: str
    decimal_odds: float
    stake: float
    settlement: str | None = None


@dataclass
class BetSettlementResult:
    bet_id: str
    status: str
    stake: float
    decimal_odds: float
    returned_amount: float
    profit_loss: float
    settlement: str | None
    reasons: list[str] = field(default_factory=list)


@dataclass
class BetExecutionSettlementSummary:
    records: list[BetSettlementResult]
    record_count: int
    approved_count: int
    placed_count: int
    settled_count: int
    won_count: int
    lost_count: int
    void_count: int
    cancelled_count: int
    pending_count: int
    total_staked: float
    total_returned: float
    total_profit_loss: float
    return_on_stake: float
    hit_rate: float
    status: str
    warnings: list[str] = field(default_factory=list)


class BetExecutionSettlementEngine:
    """
    Validates manual bet records and calculates realised performance.

    Supported statuses:
    APPROVED, PLACED, SETTLED, CANCELLED.

    Supported settlement outcomes:
    WON, LOST, VOID.

    APPROVED records are not treated as placed bets.
    PLACED records remain pending until settled.
    """

    STATUSES = {"APPROVED", "PLACED", "SETTLED", "CANCELLED"}
    SETTLEMENTS = {"WON", "LOST", "VOID"}

    def analyze(self, bets: list[Any]) -> BetExecutionSettlementSummary:
        if not isinstance(bets, list):
            raise BetExecutionSettlementError("bets must be a list.")

        results: list[BetSettlementResult] = []
        seen_ids: set[str] = set()

        approved_count = 0
        placed_count = 0
        settled_count = 0
        won_count = 0
        lost_count = 0
        void_count = 0
        cancelled_count = 0
        pending_count = 0

        total_staked = 0.0
        total_returned = 0.0
        total_profit_loss = 0.0

        for index, bet in enumerate(bets):
            bet_id = self._required_text(bet, "bet_id", index)
            fixture_id = self._required_text(bet, "fixture_id", index)
            market = self._required_text(bet, "market", index)
            outcome = self._required_text(bet, "outcome", index)

            if bet_id in seen_ids:
                raise BetExecutionSettlementError(
                    f"Duplicate bet_id: {bet_id}."
                )
            seen_ids.add(bet_id)

            status = self._required_text(bet, "status", index).upper()
            if status not in self.STATUSES:
                raise BetExecutionSettlementError(
                    f"Bet {bet_id}: unsupported status '{status}'."
                )

            odds = self._number(
                self._field(bet, "decimal_odds"),
                f"{bet_id}.decimal_odds",
            )
            stake = self._number(
                self._field(bet, "stake"),
                f"{bet_id}.stake",
            )

            if odds <= 1:
                raise BetExecutionSettlementError(
                    f"Bet {bet_id}: decimal_odds must be greater than 1."
                )
            if stake < 0:
                raise BetExecutionSettlementError(
                    f"Bet {bet_id}: stake cannot be negative."
                )

            settlement = self._field(bet, "settlement")
            if settlement is not None:
                if not isinstance(settlement, str):
                    raise BetExecutionSettlementError(
                        f"Bet {bet_id}: settlement must be text or None."
                    )
                settlement = settlement.upper()

            returned = 0.0
            profit_loss = 0.0
            reasons: list[str] = []

            if status == "APPROVED":
                if settlement is not None:
                    raise BetExecutionSettlementError(
                        f"Bet {bet_id}: approved bets cannot have a settlement."
                    )
                approved_count += 1
                reasons.append("Approved only; not confirmed as placed.")

            elif status == "CANCELLED":
                if settlement is not None:
                    raise BetExecutionSettlementError(
                        f"Bet {bet_id}: cancelled bets cannot have a settlement."
                    )
                cancelled_count += 1
                reasons.append("Cancelled; excluded from performance totals.")

            elif status == "PLACED":
                if settlement is not None:
                    raise BetExecutionSettlementError(
                        f"Bet {bet_id}: placed bets must be unsettled."
                    )
                placed_count += 1
                pending_count += 1
                total_staked += stake
                reasons.append("Placed bet awaiting settlement.")

            elif status == "SETTLED":
                if settlement not in self.SETTLEMENTS:
                    raise BetExecutionSettlementError(
                        f"Bet {bet_id}: settled bets require WON, LOST, or VOID."
                    )

                settled_count += 1

                if settlement == "WON":
                    won_count += 1
                    returned = stake * odds
                    profit_loss = returned - stake
                elif settlement == "LOST":
                    lost_count += 1
                    returned = 0.0
                    profit_loss = -stake
                else:
                    void_count += 1
                    returned = stake
                    profit_loss = 0.0

                total_staked += stake
                total_returned += returned
                total_profit_loss += profit_loss

            results.append(
                BetSettlementResult(
                    bet_id=bet_id,
                    status=status,
                    stake=stake,
                    decimal_odds=odds,
                    returned_amount=returned,
                    profit_loss=profit_loss,
                    settlement=settlement,
                    reasons=reasons,
                )
            )

        # Pending placed bets count as committed stakes, but not as settled
        # performance. Settled stakes are included in the same total.
        settled_stake = sum(
            item.stake
            for item in results
            if item.status == "SETTLED"
        )
        placed_stake = sum(
            item.stake
            for item in results
            if item.status == "PLACED"
        )
        total_staked = settled_stake + placed_stake

        return_on_stake = (
            total_profit_loss / settled_stake
            if settled_stake > 0
            else 0.0
        )
        hit_rate = (
            won_count / (won_count + lost_count)
            if won_count + lost_count > 0
            else 0.0
        )

        if not bets:
            overall_status = "NO_RECORDS"
        elif settled_count == 0:
            overall_status = "AWAITING_SETTLEMENT"
        else:
            overall_status = "PERFORMANCE_AVAILABLE"

        warnings = [
            "Only manually recorded placed and settled bets count toward performance.",
            "Pending placed bets are included in committed stake, not realised profit.",
            "Void bets return their recorded stake and do not count as wins or losses.",
            "Cancelled and approved-only records are excluded from financial totals.",
            "ROI is calculated using settled stakes only.",
        ]

        return BetExecutionSettlementSummary(
            records=results,
            record_count=len(bets),
            approved_count=approved_count,
            placed_count=placed_count,
            settled_count=settled_count,
            won_count=won_count,
            lost_count=lost_count,
            void_count=void_count,
            cancelled_count=cancelled_count,
            pending_count=pending_count,
            total_staked=total_staked,
            total_returned=total_returned,
            total_profit_loss=total_profit_loss,
            return_on_stake=return_on_stake,
            hit_rate=hit_rate,
            status=overall_status,
            warnings=warnings,
        )

    @staticmethod
    def _field(item: Any, name: str) -> Any:
        if isinstance(item, dict):
            return item.get(name)
        return getattr(item, name, None)

    @classmethod
    def _required_text(cls, item: Any, name: str, index: int) -> str:
        value = cls._field(item, name)
        if not isinstance(value, str) or not value.strip():
            raise BetExecutionSettlementError(
                f"Bet at index {index} requires a non-empty {name}."
            )
        return value.strip()

    @staticmethod
    def _number(value: Any, name: str) -> float:
        if isinstance(value, bool):
            raise BetExecutionSettlementError(
                f"{name} must be numeric, not boolean."
            )
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise BetExecutionSettlementError(
                f"{name} must be numeric."
            ) from exc

        if not (-float("inf") < result < float("inf")):
            raise BetExecutionSettlementError(
                f"{name} must be finite."
            )
        return result
