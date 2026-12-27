
"""Automated evaluation of historical betting strategies.

This engine groups betting records by strategy and evaluates settled
performance. It does not create predictions, fetch odds, place bets,
or guarantee future profitability.
"""

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


class AutomatedStrategyEvaluationError(ValueError):
    """Raised when strategy evaluation input is invalid."""


@dataclass
class StrategyEvaluation:
    strategy_name: str
    total_records: int
    settled_bets: int
    pending_bets: int
    cancelled_bets: int
    wins: int
    losses: int
    voids: int
    decisive_bets: int
    total_stake: float
    total_returned: float
    profit_loss: float
    roi: float | None
    win_rate: float | None
    loss_rate: float | None
    average_odds: float | None
    sample_sufficient: bool
    evaluation_status: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class AutomatedStrategyEvaluationResult:
    strategies: list[StrategyEvaluation]
    strategy_count: int
    qualified_count: int
    review_count: int
    rejected_count: int
    overall_status: str
    warnings: list[str] = field(default_factory=list)


class AutomatedStrategyEvaluationEngine:
    """Evaluate historical performance separately for each strategy."""

    VALID_STATUSES = {
        "APPROVED",
        "PLACED",
        "SETTLED",
        "CANCELLED",
    }

    VALID_SETTLEMENTS = {"WON", "LOST", "VOID"}

    def __init__(
        self,
        *,
        minimum_settled_bets: int = 30,
        minimum_decisive_bets: int = 20,
        minimum_roi: float = 0.02,
    ) -> None:
        if (
            isinstance(minimum_settled_bets, bool)
            or not isinstance(minimum_settled_bets, int)
            or minimum_settled_bets < 1
        ):
            raise AutomatedStrategyEvaluationError(
                "minimum_settled_bets must be a positive integer."
            )

        if (
            isinstance(minimum_decisive_bets, bool)
            or not isinstance(minimum_decisive_bets, int)
            or minimum_decisive_bets < 1
        ):
            raise AutomatedStrategyEvaluationError(
                "minimum_decisive_bets must be a positive integer."
            )

        if (
            isinstance(minimum_roi, bool)
            or not isinstance(minimum_roi, (int, float))
            or not isfinite(minimum_roi)
            or minimum_roi < -1
        ):
            raise AutomatedStrategyEvaluationError(
                "minimum_roi must be a finite number greater than or equal to -1."
            )

        self.minimum_settled_bets = minimum_settled_bets
        self.minimum_decisive_bets = minimum_decisive_bets
        self.minimum_roi = float(minimum_roi)

    @staticmethod
    def _get(record: Any, field_name: str, default: Any = None) -> Any:
        if isinstance(record, dict):
            return record.get(field_name, default)
        return getattr(record, field_name, default)

    @staticmethod
    def _number(value: Any, field_name: str) -> float:
        if isinstance(value, bool):
            raise AutomatedStrategyEvaluationError(
                f"{field_name} must be numeric."
            )

        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise AutomatedStrategyEvaluationError(
                f"{field_name} must be numeric."
            ) from exc

        if not isfinite(number):
            raise AutomatedStrategyEvaluationError(
                f"{field_name} must be finite."
            )

        return number

    def _validate_record(self, record: Any) -> dict[str, Any]:
        strategy_name = self._get(record, "strategy_name")

        if not isinstance(strategy_name, str) or not strategy_name.strip():
            raise AutomatedStrategyEvaluationError(
                "Every record must have a non-empty strategy_name."
            )

        status = self._get(record, "status")

        if not isinstance(status, str):
            raise AutomatedStrategyEvaluationError(
                f"{strategy_name}: status must be a string."
            )

        status = status.strip().upper()

        if status not in self.VALID_STATUSES:
            raise AutomatedStrategyEvaluationError(
                f"{strategy_name}: unsupported status '{status}'."
            )

        settlement = self._get(record, "settlement")

        if status == "SETTLED":
            if not isinstance(settlement, str):
                raise AutomatedStrategyEvaluationError(
                    f"{strategy_name}: settled records need a settlement."
                )

            settlement = settlement.strip().upper()

            if settlement not in self.VALID_SETTLEMENTS:
                raise AutomatedStrategyEvaluationError(
                    f"{strategy_name}: unsupported settlement '{settlement}'."
                )

            stake = self._number(self._get(record, "stake"), "stake")
            odds = self._number(
                self._get(record, "decimal_odds"), "decimal_odds"
            )

            if stake <= 0:
                raise AutomatedStrategyEvaluationError(
                    "Settled record stake must be greater than zero."
                )

            if odds <= 1:
                raise AutomatedStrategyEvaluationError(
                    "Settled record decimal_odds must be greater than 1."
                )
        else:
            settlement = None
            stake = 0.0
            odds = None

        return {
            "strategy_name": strategy_name.strip(),
            "status": status,
            "settlement": settlement,
            "stake": stake,
            "decimal_odds": odds,
        }

    def _evaluate_group(
        self,
        strategy_name: str,
        records: list[dict[str, Any]],
    ) -> StrategyEvaluation:
        settled = [r for r in records if r["status"] == "SETTLED"]
        pending = [
            r for r in records
            if r["status"] in {"APPROVED", "PLACED"}
        ]
        cancelled = [
            r for r in records if r["status"] == "CANCELLED"
        ]

        wins = [r for r in settled if r["settlement"] == "WON"]
        losses = [r for r in settled if r["settlement"] == "LOST"]
        voids = [r for r in settled if r["settlement"] == "VOID"]

        decisive_count = len(wins) + len(losses)
        total_stake = sum(r["stake"] for r in settled)

        total_returned = sum(
            r["stake"] * r["decimal_odds"]
            if r["settlement"] == "WON"
            else r["stake"]
            if r["settlement"] == "VOID"
            else 0.0
            for r in settled
        )

        profit_loss = total_returned - total_stake

        decisive_stake = sum(
            r["stake"] for r in wins + losses
        )

        roi = (
            profit_loss / decisive_stake
            if decisive_stake > 0
            else None
        )

        win_rate = (
            len(wins) / decisive_count
            if decisive_count > 0
            else None
        )

        loss_rate = (
            len(losses) / decisive_count
            if decisive_count > 0
            else None
        )

        average_odds = (
            sum(r["decimal_odds"] for r in wins + losses)
            / decisive_count
            if decisive_count > 0
            else None
        )

        sample_sufficient = (
            len(settled) >= self.minimum_settled_bets
            and decisive_count >= self.minimum_decisive_bets
        )

        reasons: list[str] = []

        if len(settled) < self.minimum_settled_bets:
            reasons.append(
                f"Only {len(settled)} settled bets; "
                f"{self.minimum_settled_bets} required."
            )

        if decisive_count < self.minimum_decisive_bets:
            reasons.append(
                f"Only {decisive_count} decisive bets; "
                f"{self.minimum_decisive_bets} required."
            )

        if not sample_sufficient:
            evaluation_status = "REVIEW"
            reasons.append("Insufficient historical evidence.")
        elif roi is not None and roi >= self.minimum_roi:
            evaluation_status = "QUALIFIED"
            reasons.append(
                "Historical ROI meets or exceeds the configured threshold."
            )
        else:
            evaluation_status = "REJECTED"
            reasons.append(
                "Historical ROI is below the configured threshold."
            )

        return StrategyEvaluation(
            strategy_name=strategy_name,
            total_records=len(records),
            settled_bets=len(settled),
            pending_bets=len(pending),
            cancelled_bets=len(cancelled),
            wins=len(wins),
            losses=len(losses),
            voids=len(voids),
            decisive_bets=decisive_count,
            total_stake=total_stake,
            total_returned=total_returned,
            profit_loss=profit_loss,
            roi=roi,
            win_rate=win_rate,
            loss_rate=loss_rate,
            average_odds=average_odds,
            sample_sufficient=sample_sufficient,
            evaluation_status=evaluation_status,
            reasons=reasons,
        )

    def analyze(
        self,
        records: list[Any],
    ) -> AutomatedStrategyEvaluationResult:
        if not isinstance(records, list):
            raise AutomatedStrategyEvaluationError(
                "records must be a list."
            )

        groups: dict[str, list[dict[str, Any]]] = {}

        for record in records:
            validated = self._validate_record(record)
            name = validated["strategy_name"]
            groups.setdefault(name, []).append(validated)

        results = [
            self._evaluate_group(name, group)
            for name, group in sorted(groups.items())
        ]

        qualified = sum(
            r.evaluation_status == "QUALIFIED" for r in results
        )
        review = sum(
            r.evaluation_status == "REVIEW" for r in results
        )
        rejected = sum(
            r.evaluation_status == "REJECTED" for r in results
        )

        if not results:
            overall_status = "NO_STRATEGIES"
        elif qualified == len(results):
            overall_status = "ALL_QUALIFIED"
        elif qualified > 0:
            overall_status = "PARTIALLY_QUALIFIED"
        elif review > 0:
            overall_status = "REVIEW_REQUIRED"
        else:
            overall_status = "NONE_QUALIFIED"

        warnings = [
            "Historical performance does not guarantee future results.",
            "Only settled records contribute to performance calculations.",
            "ROI is calculated on decisive settled stake; void bets are excluded from its denominator.",
        ]

        return AutomatedStrategyEvaluationResult(
            strategies=results,
            strategy_count=len(results),
            qualified_count=qualified,
            review_count=review,
            rejected_count=rejected,
            overall_status=overall_status,
            warnings=warnings,
        )
