
"""Market-specific historical betting performance analysis."""

from dataclasses import dataclass
import math
from typing import Any


class MarketSpecificPerformanceError(ValueError):
    """Raised when market performance input is invalid."""


@dataclass(frozen=True)
class MarketPerformanceResult:
    market: str
    record_count: int
    settled_bets: int
    decisive_bets: int
    wins: int
    losses: int
    voids: int
    total_stake: float
    decisive_stake: float
    total_returned: float
    profit_loss: float
    roi: float | None
    hit_rate: float | None
    average_winning_odds: float | None
    average_decisive_odds: float | None
    gross_profit: float
    gross_loss: float
    profit_factor: float | None
    hit_rate_confidence_lower: float | None
    hit_rate_confidence_upper: float | None
    sample_sufficient: bool
    status: str
    warnings: list[str]


@dataclass(frozen=True)
class MarketSpecificPerformanceSummary:
    market_results: dict[str, MarketPerformanceResult]
    market_count: int
    settled_bet_count: int
    evaluated_market_count: int
    insufficient_market_count: int
    best_historical_market: str | None
    worst_historical_market: str | None
    status: str
    warnings: list[str]


class MarketSpecificPerformanceEngine:
    """Evaluate historical betting performance separately by market.

    Input records must be ordered oldest first only if the caller intends
    to use the source order for any external chronological analysis.

    Only SETTLED records contribute to performance metrics.
    WON returns stake multiplied by decimal odds.
    LOST returns zero.
    VOID returns the original stake.

    ROI excludes void stakes from its denominator.
    Hit rate excludes void bets.
    Wilson intervals describe uncertainty in the observed hit rate;
    they do not establish profitability or predict future outcomes.
    """

    VALID_STATUSES = {"APPROVED", "PLACED", "SETTLED", "CANCELLED"}
    VALID_SETTLEMENTS = {"WON", "LOST", "VOID"}

    def __init__(
        self,
        *,
        minimum_required_bets: int = 30,
        confidence_z_score: float = 1.96,
        break_even_tolerance: float = 1e-12,
    ) -> None:
        if (
            isinstance(minimum_required_bets, bool)
            or not isinstance(minimum_required_bets, int)
            or minimum_required_bets < 1
        ):
            raise MarketSpecificPerformanceError(
                "minimum_required_bets must be a positive integer."
            )

        if (
            isinstance(confidence_z_score, bool)
            or not isinstance(confidence_z_score, (int, float))
            or not math.isfinite(confidence_z_score)
            or confidence_z_score <= 0
        ):
            raise MarketSpecificPerformanceError(
                "confidence_z_score must be a finite positive number."
            )

        if (
            isinstance(break_even_tolerance, bool)
            or not isinstance(break_even_tolerance, (int, float))
            or not math.isfinite(break_even_tolerance)
            or break_even_tolerance < 0
        ):
            raise MarketSpecificPerformanceError(
                "break_even_tolerance must be finite and non-negative."
            )

        self.minimum_required_bets = minimum_required_bets
        self.confidence_z_score = float(confidence_z_score)
        self.break_even_tolerance = float(break_even_tolerance)

    @staticmethod
    def _number(value: Any, field: str) -> float:
        if isinstance(value, bool):
            raise MarketSpecificPerformanceError(
                f"{field} must be a finite number."
            )

        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise MarketSpecificPerformanceError(
                f"{field} must be a finite number."
            ) from exc

        if not math.isfinite(result):
            raise MarketSpecificPerformanceError(
                f"{field} must be a finite number."
            )

        return result

    @staticmethod
    def _text(value: Any, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise MarketSpecificPerformanceError(
                f"{field} must be a non-empty string."
            )
        return value.strip()

    def _wilson_interval(
        self,
        wins: int,
        decisive_bets: int,
    ) -> tuple[float | None, float | None]:
        if decisive_bets == 0:
            return None, None

        z = self.confidence_z_score
        proportion = wins / decisive_bets
        z_squared = z * z

        denominator = 1 + z_squared / decisive_bets

        centre = (
            proportion + z_squared / (2 * decisive_bets)
        ) / denominator

        margin = (
            z
            * math.sqrt(
                (
                    proportion * (1 - proportion)
                    / decisive_bets
                )
                + z_squared / (4 * decisive_bets**2)
            )
            / denominator
        )

        return (
            max(0.0, centre - margin),
            min(1.0, centre + margin),
        )

    def _analyse_market(
        self,
        market: str,
        records: list[tuple[str, float, float, str]],
    ) -> MarketPerformanceResult:
        wins = 0
        losses = 0
        voids = 0

        total_stake = 0.0
        decisive_stake = 0.0
        total_returned = 0.0

        gross_profit = 0.0
        gross_loss = 0.0

        winning_odds: list[float] = []
        decisive_odds: list[float] = []

        for _, stake, odds, settlement in records:
            total_stake += stake

            if settlement == "WON":
                wins += 1
                returned = stake * odds
                profit = stake * (odds - 1)

                total_returned += returned
                decisive_stake += stake
                gross_profit += profit
                winning_odds.append(odds)
                decisive_odds.append(odds)

            elif settlement == "LOST":
                losses += 1
                decisive_stake += stake
                gross_loss += stake
                decisive_odds.append(odds)

            else:
                voids += 1
                total_returned += stake

        decisive_bets = wins + losses
        profit_loss = gross_profit - gross_loss

        roi = (
            profit_loss / decisive_stake
            if decisive_stake > 0
            else None
        )

        hit_rate = (
            wins / decisive_bets
            if decisive_bets > 0
            else None
        )

        average_winning_odds = (
            sum(winning_odds) / len(winning_odds)
            if winning_odds
            else None
        )

        average_decisive_odds = (
            sum(decisive_odds) / len(decisive_odds)
            if decisive_odds
            else None
        )

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else None
        )

        confidence_lower, confidence_upper = self._wilson_interval(
            wins,
            decisive_bets,
        )

        sample_sufficient = (
            decisive_bets >= self.minimum_required_bets
        )

        warnings: list[str] = []

        if decisive_bets == 0:
            status = "NO_DECISIVE_BETS"
            warnings.append(
                "No decisive settled bets are available for this market."
            )
        elif not sample_sufficient:
            status = "INSUFFICIENT_DATA"
            warnings.append(
                f"Only {decisive_bets} decisive bets are available; "
                f"{self.minimum_required_bets} are required."
            )
        elif profit_loss > self.break_even_tolerance:
            status = "POSITIVE_HISTORICAL_RETURN"
        elif profit_loss < -self.break_even_tolerance:
            status = "NEGATIVE_HISTORICAL_RETURN"
        else:
            status = "BREAK_EVEN"

        if voids:
            warnings.append(
                "Void stakes are excluded from the ROI denominator."
            )

        if gross_loss == 0 and gross_profit > 0:
            warnings.append(
                "Profit factor is undefined because there are no losing stakes."
            )

        if decisive_bets:
            warnings.append(
                "The Wilson interval describes hit-rate uncertainty, "
                "not profitability."
            )

        return MarketPerformanceResult(
            market=market,
            record_count=len(records),
            settled_bets=len(records),
            decisive_bets=decisive_bets,
            wins=wins,
            losses=losses,
            voids=voids,
            total_stake=total_stake,
            decisive_stake=decisive_stake,
            total_returned=total_returned,
            profit_loss=profit_loss,
            roi=roi,
            hit_rate=hit_rate,
            average_winning_odds=average_winning_odds,
            average_decisive_odds=average_decisive_odds,
            gross_profit=gross_profit,
            gross_loss=gross_loss,
            profit_factor=profit_factor,
            hit_rate_confidence_lower=confidence_lower,
            hit_rate_confidence_upper=confidence_upper,
            sample_sufficient=sample_sufficient,
            status=status,
            warnings=warnings,
        )

    def analyze(
        self,
        bets: list[Any],
    ) -> MarketSpecificPerformanceSummary:
        if not isinstance(bets, list):
            raise MarketSpecificPerformanceError(
                "bets must be supplied as a list."
            )

        seen_ids: set[str] = set()
        grouped: dict[
            str, list[tuple[str, float, float, str]]
        ] = {}

        settled_bet_count = 0

        for index, bet in enumerate(bets):
            bet_id = self._text(
                getattr(bet, "bet_id", None),
                f"bets[{index}].bet_id",
            )

            if bet_id in seen_ids:
                raise MarketSpecificPerformanceError(
                    f"Duplicate bet_id: {bet_id}."
                )
            seen_ids.add(bet_id)

            status = self._text(
                getattr(bet, "status", None),
                f"bets[{index}].status",
            ).upper()

            if status not in self.VALID_STATUSES:
                raise MarketSpecificPerformanceError(
                    f"Unsupported bet status: {status}."
                )

            if status != "SETTLED":
                continue

            settlement = self._text(
                getattr(bet, "settlement", None),
                f"bets[{index}].settlement",
            ).upper()

            if settlement not in self.VALID_SETTLEMENTS:
                raise MarketSpecificPerformanceError(
                    f"Unsupported settlement: {settlement}."
                )

            market = self._text(
                getattr(bet, "market", None),
                f"bets[{index}].market",
            )

            stake = self._number(
                getattr(bet, "stake", None),
                f"bets[{index}].stake",
            )

            odds = self._number(
                getattr(bet, "decimal_odds", None),
                f"bets[{index}].decimal_odds",
            )

            if stake <= 0:
                raise MarketSpecificPerformanceError(
                    f"Bet {bet_id} stake must be greater than zero."
                )

            if odds <= 1:
                raise MarketSpecificPerformanceError(
                    f"Bet {bet_id} decimal odds must be greater than 1."
                )

            grouped.setdefault(market, []).append(
                (bet_id, stake, odds, settlement)
            )
            settled_bet_count += 1

        market_results = {
            market: self._analyse_market(market, records)
            for market, records in sorted(grouped.items())
        }

        evaluated = [
            result
            for result in market_results.values()
            if result.sample_sufficient
        ]

        insufficient = [
            result
            for result in market_results.values()
            if not result.sample_sufficient
        ]

        best_market = None
        worst_market = None

        if evaluated:
            best_market = max(
                evaluated,
                key=lambda result: (
                    result.roi if result.roi is not None else float("-inf"),
                    result.decisive_bets,
                    result.market,
                ),
            ).market

            worst_market = min(
                evaluated,
                key=lambda result: (
                    result.roi if result.roi is not None else float("inf"),
                    -result.decisive_bets,
                    result.market,
                ),
            ).market

        warnings = [
            "Historical market performance does not predict future profitability.",
            "Market comparisons may be affected by different odds, periods, "
            "sample sizes and selection methods.",
            "Markets with insufficient samples must not be treated as proven strategies.",
        ]

        if not market_results:
            warnings.append(
                "No settled market records were available for analysis."
            )

        return MarketSpecificPerformanceSummary(
            market_results=market_results,
            market_count=len(market_results),
            settled_bet_count=settled_bet_count,
            evaluated_market_count=len(evaluated),
            insufficient_market_count=len(insufficient),
            best_historical_market=best_market,
            worst_historical_market=worst_market,
            status=(
                "ANALYSIS_AVAILABLE"
                if market_results
                else "NO_SETTLED_MARKET_DATA"
            ),
            warnings=warnings,
        )
