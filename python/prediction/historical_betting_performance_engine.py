
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class HistoricalBettingPerformanceError(ValueError):
    """Raised when historical betting records are invalid."""


@dataclass
class PerformanceBreakdown:
    category: str
    record_count: int
    wins: int
    losses: int
    voids: int
    total_stake: float
    total_returned: float
    profit_loss: float
    roi: float
    hit_rate: float


@dataclass
class HistoricalBettingPerformanceResult:
    record_count: int
    settled_count: int
    wins: int
    losses: int
    voids: int
    total_stake: float
    decisive_stake: float
    total_returned: float
    profit_loss: float
    roi: float
    hit_rate: float
    loss_rate: float
    void_rate: float
    average_winning_profit: float
    average_losing_loss: float
    longest_winning_streak: int
    longest_losing_streak: int
    market_performance: dict[str, PerformanceBreakdown]
    odds_range_performance: dict[str, PerformanceBreakdown]
    sample_sufficient: bool
    minimum_required_bets: int
    status: str
    warnings: list[str] = field(default_factory=list)


class HistoricalBettingPerformanceEngine:
    """
    Analyses historical manual bet records.

    Input records must be in chronological order, oldest first.

    Only records with status SETTLED are included in performance
    calculations. APPROVED, PLACED, and CANCELLED records are ignored.

    ROI uses decisive stakes (WON and LOST); VOID bets are excluded
    from the ROI denominator because their stakes are returned.

    This engine does not predict future results or guarantee profitability.
    """

    SETTLEMENTS = {"WON", "LOST", "VOID"}

    ODDS_RANGES = (
        ("below_1_50", 0.0, 1.50),
        ("1_50_to_1_99", 1.50, 2.00),
        ("2_00_to_2_49", 2.00, 2.50),
        ("2_50_to_2_99", 2.50, 3.00),
        ("3_00_to_4_99", 3.00, 5.00),
        ("5_00_plus", 5.00, float("inf")),
    )

    def __init__(self, *, minimum_required_bets: int = 30) -> None:
        if (
            isinstance(minimum_required_bets, bool)
            or not isinstance(minimum_required_bets, int)
            or minimum_required_bets < 1
        ):
            raise HistoricalBettingPerformanceError(
                "minimum_required_bets must be a positive integer."
            )

        self.minimum_required_bets = minimum_required_bets

    def analyze(self, bets: list[Any]) -> HistoricalBettingPerformanceResult:
        if not isinstance(bets, list):
            raise HistoricalBettingPerformanceError(
                "bets must be a list."
            )

        seen_ids: set[str] = set()
        settled: list[dict[str, Any]] = []

        for index, bet in enumerate(bets):
            bet_id = self._text(bet, "bet_id", index)
            if bet_id in seen_ids:
                raise HistoricalBettingPerformanceError(
                    f"Duplicate bet_id: {bet_id}."
                )
            seen_ids.add(bet_id)

            status = self._text(bet, "status", index).upper()
            if status not in {"APPROVED", "PLACED", "SETTLED", "CANCELLED"}:
                raise HistoricalBettingPerformanceError(
                    f"Bet {bet_id}: unsupported status '{status}'."
                )

            if status != "SETTLED":
                continue

            settlement = self._text(bet, "settlement", index).upper()
            if settlement not in self.SETTLEMENTS:
                raise HistoricalBettingPerformanceError(
                    f"Bet {bet_id}: invalid settlement."
                )

            market = self._text(bet, "market", index)

            stake = self._number(
                self._field(bet, "stake"),
                f"{bet_id}.stake",
            )
            odds = self._number(
                self._field(bet, "decimal_odds"),
                f"{bet_id}.decimal_odds",
            )

            if stake < 0:
                raise HistoricalBettingPerformanceError(
                    f"Bet {bet_id}: stake cannot be negative."
                )
            if odds <= 1:
                raise HistoricalBettingPerformanceError(
                    f"Bet {bet_id}: decimal_odds must be greater than 1."
                )

            if settlement == "WON":
                returned = stake * odds
                profit = returned - stake
            elif settlement == "LOST":
                returned = 0.0
                profit = -stake
            else:
                returned = stake
                profit = 0.0

            settled.append(
                {
                    "bet_id": bet_id,
                    "market": market,
                    "settlement": settlement,
                    "stake": stake,
                    "odds": odds,
                    "returned": returned,
                    "profit": profit,
                }
            )

        wins = sum(item["settlement"] == "WON" for item in settled)
        losses = sum(item["settlement"] == "LOST" for item in settled)
        voids = sum(item["settlement"] == "VOID" for item in settled)

        total_stake = sum(item["stake"] for item in settled)
        decisive_stake = sum(
            item["stake"]
            for item in settled
            if item["settlement"] in {"WON", "LOST"}
        )
        total_returned = sum(item["returned"] for item in settled)
        profit_loss = sum(item["profit"] for item in settled)

        decisive_count = wins + losses
        roi = profit_loss / decisive_stake if decisive_stake else 0.0
        hit_rate = wins / decisive_count if decisive_count else 0.0
        loss_rate = losses / decisive_count if decisive_count else 0.0
        void_rate = voids / len(settled) if settled else 0.0

        winning_profits = [
            item["profit"] for item in settled
            if item["settlement"] == "WON"
        ]
        losing_losses = [
            abs(item["profit"]) for item in settled
            if item["settlement"] == "LOST"
        ]

        average_winning_profit = (
            sum(winning_profits) / len(winning_profits)
            if winning_profits else 0.0
        )
        average_losing_loss = (
            sum(losing_losses) / len(losing_losses)
            if losing_losses else 0.0
        )

        longest_winning_streak, longest_losing_streak = (
            self._streaks(settled)
        )

        market_performance: dict[str, PerformanceBreakdown] = {}
        markets = sorted({item["market"] for item in settled})

        for market in markets:
            market_items = [
                item for item in settled if item["market"] == market
            ]
            market_performance[market] = self._breakdown(
                market, market_items
            )

        odds_range_performance: dict[str, PerformanceBreakdown] = {}
        for label, lower, upper in self.ODDS_RANGES:
            range_items = [
                item for item in settled
                if lower <= item["odds"] < upper
            ]
            if range_items:
                odds_range_performance[label] = self._breakdown(
                    label, range_items
                )

        sample_sufficient = decisive_count >= self.minimum_required_bets

        if not settled:
            status = "NO_SETTLED_BETS"
        elif not sample_sufficient:
            status = "INSUFFICIENT_DATA"
        else:
            status = "PERFORMANCE_AVAILABLE"

        warnings = [
            "Historical performance does not predict future profitability.",
            "Input records must be ordered oldest first for valid streak calculations.",
            "ROI excludes void stakes from its denominator.",
            "Hit rate and loss rate exclude void bets.",
            "Market and odds-range results are descriptive, not proof of an edge.",
        ]

        if not sample_sufficient:
            warnings.append(
                f"Only {decisive_count} decisive bets are available; "
                f"{self.minimum_required_bets} are required for the "
                "configured minimum sample."
            )

        return HistoricalBettingPerformanceResult(
            record_count=len(bets),
            settled_count=len(settled),
            wins=wins,
            losses=losses,
            voids=voids,
            total_stake=total_stake,
            decisive_stake=decisive_stake,
            total_returned=total_returned,
            profit_loss=profit_loss,
            roi=roi,
            hit_rate=hit_rate,
            loss_rate=loss_rate,
            void_rate=void_rate,
            average_winning_profit=average_winning_profit,
            average_losing_loss=average_losing_loss,
            longest_winning_streak=longest_winning_streak,
            longest_losing_streak=longest_losing_streak,
            market_performance=market_performance,
            odds_range_performance=odds_range_performance,
            sample_sufficient=sample_sufficient,
            minimum_required_bets=self.minimum_required_bets,
            status=status,
            warnings=warnings,
        )

    @staticmethod
    def _field(item: Any, name: str) -> Any:
        if isinstance(item, dict):
            return item.get(name)
        return getattr(item, name, None)

    @classmethod
    def _text(cls, item: Any, name: str, index: int) -> str:
        value = cls._field(item, name)
        if not isinstance(value, str) or not value.strip():
            raise HistoricalBettingPerformanceError(
                f"Bet at index {index} requires non-empty {name}."
            )
        return value.strip()

    @staticmethod
    def _number(value: Any, name: str) -> float:
        if isinstance(value, bool):
            raise HistoricalBettingPerformanceError(
                f"{name} must be numeric, not boolean."
            )
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise HistoricalBettingPerformanceError(
                f"{name} must be numeric."
            ) from exc

        if not (-float("inf") < result < float("inf")):
            raise HistoricalBettingPerformanceError(
                f"{name} must be finite."
            )
        return result

    @staticmethod
    def _streaks(
        settled: list[dict[str, Any]],
    ) -> tuple[int, int]:
        current_win = 0
        current_loss = 0
        longest_win = 0
        longest_loss = 0

        for item in settled:
            outcome = item["settlement"]

            # Void bets do not break a decisive win/loss streak.
            if outcome == "VOID":
                continue

            if outcome == "WON":
                current_win += 1
                current_loss = 0
            else:
                current_loss += 1
                current_win = 0

            longest_win = max(longest_win, current_win)
            longest_loss = max(longest_loss, current_loss)

        return longest_win, longest_loss

    @staticmethod
    def _breakdown(
        category: str,
        items: list[dict[str, Any]],
    ) -> PerformanceBreakdown:
        wins = sum(item["settlement"] == "WON" for item in items)
        losses = sum(item["settlement"] == "LOST" for item in items)
        voids = sum(item["settlement"] == "VOID" for item in items)

        total_stake = sum(item["stake"] for item in items)
        decisive_stake = sum(
            item["stake"] for item in items
            if item["settlement"] in {"WON", "LOST"}
        )
        returned = sum(item["returned"] for item in items)
        profit = sum(item["profit"] for item in items)

        decisive_count = wins + losses

        return PerformanceBreakdown(
            category=category,
            record_count=len(items),
            wins=wins,
            losses=losses,
            voids=voids,
            total_stake=total_stake,
            total_returned=returned,
            profit_loss=profit,
            roi=profit / decisive_stake if decisive_stake else 0.0,
            hit_rate=wins / decisive_count if decisive_count else 0.0,
        )