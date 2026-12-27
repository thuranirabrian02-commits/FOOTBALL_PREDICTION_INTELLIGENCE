
"""Risk-adjusted ranking and selection of evaluated betting strategies.

This engine ranks strategy evaluations produced by Engine 049 and can
use drawdown and losing-streak information from Engine 044.

It does not create predictions, fetch odds, place bets, or guarantee
future performance.

The risk-adjusted score is a transparent screening heuristic. It is
not a Sharpe ratio or a statistically validated risk-adjusted return.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Any


class RiskAdjustedStrategySelectionError(ValueError):
    """Raised when strategy evaluation or risk data is invalid."""


@dataclass(frozen=True)
class StrategyRiskAdjustedResult:
    strategy_name: str
    evaluation_status: str
    selection_status: str
    roi: float
    win_rate: float
    loss_rate: float
    average_odds: float
    decisive_bets: int
    sample_sufficient: bool
    maximum_drawdown_percentage: float | None
    longest_losing_streak: int | None
    risk_status: str
    risk_adjusted_score: float
    rank: int | None
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RiskAdjustedStrategySelectionResult:
    strategies: tuple[StrategyRiskAdjustedResult, ...]
    strategy_count: int
    qualified_count: int
    review_count: int
    rejected_count: int
    selected_strategy: str | None
    overall_status: str
    warnings: tuple[str, ...]


class RiskAdjustedStrategySelectionEngine:
    """Rank evaluated strategies using profitability and risk indicators."""

    VALID_EVALUATION_STATUSES = {
        "QUALIFIED",
        "REVIEW",
        "REJECTED",
    }

    VALID_RISK_STATUSES = {
        "NORMAL",
        "WARNING",
        "RESTRICTED",
        "STOP",
    }

    def __init__(
        self,
        *,
        minimum_roi: float = 0.02,
        minimum_decisive_bets: int = 20,
        maximum_loss_rate: float = 0.65,
        maximum_average_odds: float = 3.00,
        maximum_drawdown_percentage: float = 0.15,
        maximum_losing_streak: int = 7,
    ) -> None:
        self.minimum_roi = self._finite_number(
            minimum_roi,
            "minimum_roi",
        )

        self.maximum_loss_rate = self._finite_number(
            maximum_loss_rate,
            "maximum_loss_rate",
        )

        self.maximum_average_odds = self._finite_number(
            maximum_average_odds,
            "maximum_average_odds",
        )

        self.maximum_drawdown_percentage = self._finite_number(
            maximum_drawdown_percentage,
            "maximum_drawdown_percentage",
        )

        if self.minimum_roi < -1:
            raise RiskAdjustedStrategySelectionError(
                "minimum_roi cannot be below -1."
            )

        if (
            isinstance(minimum_decisive_bets, bool)
            or not isinstance(minimum_decisive_bets, int)
            or minimum_decisive_bets < 1
        ):
            raise RiskAdjustedStrategySelectionError(
                "minimum_decisive_bets must be a positive integer."
            )

        if not 0 <= self.maximum_loss_rate <= 1:
            raise RiskAdjustedStrategySelectionError(
                "maximum_loss_rate must be between 0 and 1."
            )

        if self.maximum_average_odds <= 1:
            raise RiskAdjustedStrategySelectionError(
                "maximum_average_odds must be greater than 1."
            )

        if not 0 < self.maximum_drawdown_percentage <= 1:
            raise RiskAdjustedStrategySelectionError(
                "maximum_drawdown_percentage must be in (0, 1]."
            )

        if (
            isinstance(maximum_losing_streak, bool)
            or not isinstance(maximum_losing_streak, int)
            or maximum_losing_streak < 1
        ):
            raise RiskAdjustedStrategySelectionError(
                "maximum_losing_streak must be a positive integer."
            )

        # Assign validated configuration only after validation.
        self.minimum_decisive_bets = minimum_decisive_bets
        self.maximum_losing_streak = maximum_losing_streak

    @staticmethod
    def _get(
        record: Any,
        key: str,
        default: Any = None,
    ) -> Any:
        if isinstance(record, dict):
            return record.get(key, default)

        return getattr(record, key, default)

    @staticmethod
    def _finite_number(
        value: Any,
        field: str,
    ) -> float:
        if isinstance(value, bool):
            raise RiskAdjustedStrategySelectionError(
                f"{field} must be numeric, not boolean."
            )

        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise RiskAdjustedStrategySelectionError(
                f"{field} must be numeric."
            ) from exc

        if not isfinite(number):
            raise RiskAdjustedStrategySelectionError(
                f"{field} must be finite."
            )

        return number

    @staticmethod
    def _non_negative_integer(
        value: Any,
        field: str,
    ) -> int:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise RiskAdjustedStrategySelectionError(
                f"{field} must be a non-negative integer."
            )

        return value

    def _validate_evaluation(
        self,
        evaluation: Any,
    ) -> dict[str, Any]:
        name = self._get(evaluation, "strategy_name")

        if not isinstance(name, str) or not name.strip():
            raise RiskAdjustedStrategySelectionError(
                "Every strategy must have a non-empty strategy_name."
            )

        name = name.strip()

        evaluation_status = self._get(
            evaluation,
            "evaluation_status",
        )

        if (
            not isinstance(evaluation_status, str)
            or evaluation_status not in self.VALID_EVALUATION_STATUSES
        ):
            raise RiskAdjustedStrategySelectionError(
                f"Strategy '{name}' has an invalid evaluation_status."
            )

        roi = self._finite_number(
            self._get(evaluation, "roi"),
            f"{name}.roi",
        )

        win_rate = self._finite_number(
            self._get(evaluation, "win_rate"),
            f"{name}.win_rate",
        )

        loss_rate = self._finite_number(
            self._get(evaluation, "loss_rate"),
            f"{name}.loss_rate",
        )

        average_odds = self._finite_number(
            self._get(evaluation, "average_odds"),
            f"{name}.average_odds",
        )

        decisive_bets = self._non_negative_integer(
            self._get(evaluation, "decisive_bets"),
            f"{name}.decisive_bets",
        )

        if not 0 <= win_rate <= 1:
            raise RiskAdjustedStrategySelectionError(
                f"Strategy '{name}' win_rate must be between 0 and 1."
            )

        if not 0 <= loss_rate <= 1:
            raise RiskAdjustedStrategySelectionError(
                f"Strategy '{name}' loss_rate must be between 0 and 1."
            )

        if average_odds < 0:
            raise RiskAdjustedStrategySelectionError(
                f"Strategy '{name}' average_odds cannot be negative."
            )

        sample_sufficient = self._get(
            evaluation,
            "sample_sufficient",
        )

        if not isinstance(sample_sufficient, bool):
            raise RiskAdjustedStrategySelectionError(
                f"Strategy '{name}' sample_sufficient must be boolean."
            )

        return {
            "strategy_name": name,
            "evaluation_status": evaluation_status,
            "roi": roi,
            "win_rate": win_rate,
            "loss_rate": loss_rate,
            "average_odds": average_odds,
            "decisive_bets": decisive_bets,
            "sample_sufficient": sample_sufficient,
        }

    def _validate_risk_profile(
        self,
        strategy_name: str,
        profile: Any | None,
    ) -> dict[str, Any]:
        if profile is None:
            return {
                "maximum_drawdown_percentage": None,
                "longest_losing_streak": None,
                "risk_status": "UNKNOWN",
            }

        drawdown_value = self._get(
            profile,
            "maximum_drawdown_percentage",
        )

        streak_value = self._get(
            profile,
            "longest_losing_streak",
        )

        risk_status = self._get(
            profile,
            "risk_status",
            "NORMAL",
        )

        drawdown = None

        if drawdown_value is not None:
            drawdown = self._finite_number(
                drawdown_value,
                f"{strategy_name}.maximum_drawdown_percentage",
            )

            if not 0 <= drawdown <= 1:
                raise RiskAdjustedStrategySelectionError(
                    f"Strategy '{strategy_name}' drawdown must be "
                    "between 0 and 1."
                )

        streak = None

        if streak_value is not None:
            streak = self._non_negative_integer(
                streak_value,
                f"{strategy_name}.longest_losing_streak",
            )

        if (
            not isinstance(risk_status, str)
            or risk_status not in self.VALID_RISK_STATUSES
        ):
            raise RiskAdjustedStrategySelectionError(
                f"Strategy '{strategy_name}' has an invalid risk_status."
            )

        return {
            "maximum_drawdown_percentage": drawdown,
            "longest_losing_streak": streak,
            "risk_status": risk_status,
        }

    def _evaluate_one(
        self,
        data: dict[str, Any],
        risk_profile: Any | None,
    ) -> StrategyRiskAdjustedResult:
        name = data["strategy_name"]

        risk = self._validate_risk_profile(
            name,
            risk_profile,
        )

        reasons: list[str] = []

        evaluation_status = data["evaluation_status"]
        selection_status = "QUALIFIED"

        if evaluation_status == "REJECTED":
            selection_status = "REJECTED"
            reasons.append(
                "The strategy was rejected by Engine 049."
            )

        elif evaluation_status == "REVIEW":
            selection_status = "REVIEW"
            reasons.append(
                "Engine 049 requires further evidence for this strategy."
            )

        if not data["sample_sufficient"]:
            selection_status = "REVIEW"
            reasons.append(
                "The historical sample is insufficient."
            )

        if data["decisive_bets"] < self.minimum_decisive_bets:
            selection_status = "REVIEW"
            reasons.append(
                "The number of decisive bets is below the selection minimum."
            )

        if data["roi"] < self.minimum_roi:
            selection_status = "REJECTED"
            reasons.append(
                "ROI is below the required minimum."
            )

        if data["loss_rate"] > self.maximum_loss_rate:
            selection_status = "REJECTED"
            reasons.append(
                "Loss rate exceeds the permitted maximum."
            )

        if (
            data["average_odds"] > self.maximum_average_odds
            and data["average_odds"] > 0
        ):
            if selection_status != "REJECTED":
                selection_status = "REVIEW"

            reasons.append(
                "Average odds exceed the configured risk threshold."
            )

        drawdown = risk["maximum_drawdown_percentage"]
        streak = risk["longest_losing_streak"]
        risk_status = risk["risk_status"]

        if risk_status == "STOP":
            selection_status = "REJECTED"
            reasons.append(
                "Risk profile is at STOP status."
            )

        elif risk_status == "RESTRICTED":
            if selection_status != "REJECTED":
                selection_status = "REVIEW"

            reasons.append(
                "Risk profile is RESTRICTED; strategy needs review."
            )

        elif risk_status == "WARNING":
            if selection_status == "QUALIFIED":
                selection_status = "REVIEW"

            reasons.append(
                "Risk profile is at WARNING status."
            )

        if drawdown is not None:
            if drawdown >= self.maximum_drawdown_percentage:
                selection_status = "REJECTED"
                reasons.append(
                    "Maximum historical drawdown reaches the configured limit."
                )
        else:
            reasons.append(
                "Drawdown data was not supplied; risk assessment is incomplete."
            )

            if selection_status == "QUALIFIED":
                selection_status = "REVIEW"

        if streak is not None:
            if streak >= self.maximum_losing_streak:
                selection_status = "REJECTED"
                reasons.append(
                    "Longest losing streak reaches the configured limit."
                )
        else:
            reasons.append(
                "Losing-streak data was not supplied."
            )

            if selection_status == "QUALIFIED":
                selection_status = "REVIEW"

        # Transparent screening heuristic:
        # - Higher loss rates reduce the score.
        # - Average odds above 2.00 add a penalty.
        # - Smaller samples reduce the score.
        # - Drawdown and losing streaks reduce the score.
        odds_penalty = (
            max(data["average_odds"] - 2.0, 0.0) * 0.25
        )

        risk_denominator = (
            1.0 + data["loss_rate"] + odds_penalty
        )

        sample_factor = min(
            1.0,
            sqrt(
                data["decisive_bets"]
                / self.minimum_decisive_bets
            ),
        )

        drawdown_factor = 1.0

        if drawdown is not None:
            drawdown_factor = max(
                0.0,
                1.0 - drawdown,
            )

        streak_factor = 1.0

        if streak is not None:
            streak_factor = 1.0 / (
                1.0 + (streak * 0.05)
            )

        score = (
            data["roi"]
            / risk_denominator
            * sample_factor
            * drawdown_factor
            * streak_factor
        )

        return StrategyRiskAdjustedResult(
            strategy_name=name,
            evaluation_status=evaluation_status,
            selection_status=selection_status,
            roi=data["roi"],
            win_rate=data["win_rate"],
            loss_rate=data["loss_rate"],
            average_odds=data["average_odds"],
            decisive_bets=data["decisive_bets"],
            sample_sufficient=data["sample_sufficient"],
            maximum_drawdown_percentage=drawdown,
            longest_losing_streak=streak,
            risk_status=risk_status,
            risk_adjusted_score=score,
            rank=None,
            reasons=tuple(reasons),
        )

    def analyze(
        self,
        evaluations: list[Any],
        *,
        risk_profiles: dict[str, Any] | None = None,
    ) -> RiskAdjustedStrategySelectionResult:
        if not isinstance(evaluations, list):
            raise RiskAdjustedStrategySelectionError(
                "evaluations must be a list."
            )

        if (
            risk_profiles is not None
            and not isinstance(risk_profiles, dict)
        ):
            raise RiskAdjustedStrategySelectionError(
                "risk_profiles must be a dictionary keyed by strategy name."
            )

        names: set[str] = set()
        results: list[StrategyRiskAdjustedResult] = []

        for evaluation in evaluations:
            data = self._validate_evaluation(evaluation)
            name = data["strategy_name"]

            if name in names:
                raise RiskAdjustedStrategySelectionError(
                    f"Duplicate strategy name: '{name}'."
                )

            names.add(name)

            profile = None

            if risk_profiles is not None:
                profile = risk_profiles.get(name)

            result = self._evaluate_one(
                data,
                profile,
            )

            results.append(result)

        status_order = {
            "QUALIFIED": 0,
            "REVIEW": 1,
            "REJECTED": 2,
        }

        results.sort(
            key=lambda item: (
                status_order[item.selection_status],
                -item.risk_adjusted_score,
                -item.roi,
                item.strategy_name.lower(),
            )
        )

        ranked_results = tuple(
            StrategyRiskAdjustedResult(
                **{
                    **item.__dict__,
                    "rank": index + 1,
                }
            )
            for index, item in enumerate(results)
        )

        qualified_count = sum(
            item.selection_status == "QUALIFIED"
            for item in ranked_results
        )

        review_count = sum(
            item.selection_status == "REVIEW"
            for item in ranked_results
        )

        rejected_count = sum(
            item.selection_status == "REJECTED"
            for item in ranked_results
        )

        selected_strategy = next(
            (
                item.strategy_name
                for item in ranked_results
                if item.selection_status == "QUALIFIED"
            ),
            None,
        )

        if not ranked_results:
            overall_status = "NO_STRATEGIES"

        elif qualified_count == len(ranked_results):
            overall_status = "ALL_QUALIFIED"

        elif qualified_count > 0:
            overall_status = "SELECTION_AVAILABLE"

        elif review_count > 0:
            overall_status = "REVIEW_REQUIRED"

        else:
            overall_status = "NONE_QUALIFIED"

        warnings: list[str] = []

        if risk_profiles is None:
            warnings.append(
                "No drawdown or losing-streak profiles were supplied. "
                "Strategies cannot receive full risk clearance."
            )

        else:
            missing_profiles = names.difference(risk_profiles.keys())

            if missing_profiles:
                warnings.append(
                    "Some strategies have no matching risk profile: "
                    + ", ".join(sorted(missing_profiles))
                )

        warnings.append(
            "Risk-adjusted scores are screening heuristics, not "
            "guarantees or validated risk-adjusted return statistics."
        )

        return RiskAdjustedStrategySelectionResult(
            strategies=ranked_results,
            strategy_count=len(ranked_results),
            qualified_count=qualified_count,
            review_count=review_count,
            rejected_count=rejected_count,
            selected_strategy=selected_strategy,
            overall_status=overall_status,
            warnings=tuple(warnings),
        )
