
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import math


class FinalBettingDecisionError(ValueError):
    """Raised when final betting decision inputs are invalid."""


@dataclass
class FinalBettingDecision:
    decision_type: str
    fixture_ids: tuple[str, ...]
    market: str
    outcome: str
    decimal_odds: float
    expected_value: float
    approved_stake: float
    status: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class FinalBettingDecisionResult:
    decisions: list[FinalBettingDecision]
    candidate_count: int
    approved_count: int
    rejected_count: int
    strategy_status: str
    drawdown_status: str
    status: str
    warnings: list[str] = field(default_factory=list)


class FinalBettingDecisionEngine:
    """
    Final decision gate for single selections and accumulators.

    Singles require an APPROVED Engine 041 risk-control record.

    Accumulators require:
        1. VALIDATED Engine 056 construction status.
        2. Explicit accumulator risk approval.
        3. A reliable joint probability.
        4. Positive expected value.

    Strategy and drawdown gates are fail-closed.

    This engine does not fetch odds, place bets, or guarantee profitability.
    """

    ALLOWED_STRATEGY_STATUSES = {
        "QUALIFIED",
        "APPROVED",
        "READY",
    }

    ALLOWED_DRAWDOWN_STATUSES = {
        "NORMAL",
    }

    def __init__(
        self,
        *,
        minimum_expected_value: float = 0.0,
        maximum_decisions: int = 5,
    ) -> None:
        self.minimum_expected_value = self._number(
            minimum_expected_value,
            "minimum_expected_value",
        )

        if self.minimum_expected_value < 0:
            raise FinalBettingDecisionError(
                "minimum_expected_value cannot be negative."
            )

        if (
            isinstance(maximum_decisions, bool)
            or not isinstance(maximum_decisions, int)
            or maximum_decisions < 1
        ):
            raise FinalBettingDecisionError(
                "maximum_decisions must be a positive integer."
            )

        self.maximum_decisions = maximum_decisions

    @staticmethod
    def _number(value: Any, name: str) -> float:
        if isinstance(value, bool):
            raise FinalBettingDecisionError(
                f"{name} must be numeric, not boolean."
            )

        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise FinalBettingDecisionError(
                f"{name} must be numeric."
            ) from exc

        if not math.isfinite(result):
            raise FinalBettingDecisionError(
                f"{name} must be finite."
            )

        return result

    @staticmethod
    def _field(source: Any, name: str, default: Any = None) -> Any:
        if isinstance(source, dict):
            return source.get(name, default)

        return getattr(source, name, default)

    @staticmethod
    def _status(source: Any, name: str) -> str:
        value = FinalBettingDecisionEngine._field(
            source, name, ""
        )

        if not isinstance(value, str):
            raise FinalBettingDecisionError(
                f"{name} must be text."
            )

        return value.strip().upper()

    def _validate_strategy_and_drawdown(
        self,
        strategy_status: str,
        drawdown_status: str,
    ) -> list[str]:
        reasons = []

        if strategy_status not in self.ALLOWED_STRATEGY_STATUSES:
            reasons.append(
                f"Strategy gate blocked: {strategy_status}."
            )

        if drawdown_status not in self.ALLOWED_DRAWDOWN_STATUSES:
            reasons.append(
                f"Drawdown gate blocked: {drawdown_status}."
            )

        return reasons

    def _single_candidates(
        self,
        best_market_result: Any,
        risk_control_result: Any,
        fixture_id: str,
    ) -> list[FinalBettingDecision]:
        selected = self._field(
            best_market_result, "selected"
        )

        if selected is None:
            return []

        if not isinstance(fixture_id, str) or not fixture_id.strip():
            raise FinalBettingDecisionError(
                "fixture_id is required for a selected single market."
            )

        market = self._field(selected, "market")
        outcome = self._field(selected, "outcome")

        if not isinstance(market, str) or not market.strip():
            raise FinalBettingDecisionError(
                "Selected market must have a valid market name."
            )

        if not isinstance(outcome, str) or not outcome.strip():
            raise FinalBettingDecisionError(
                "Selected market must have a valid outcome."
            )

        if self._status(selected, "selection_status") != "SELECTED":
            return []

        if self._status(selected, "screening_status") != "QUALIFIED":
            return []

        expected_value = self._number(
            self._field(selected, "expected_value"),
            "single expected_value",
        )

        decimal_odds = self._number(
            self._field(selected, "decimal_odds"),
            "single decimal_odds",
        )

        if decimal_odds <= 1:
            raise FinalBettingDecisionError(
                "Single decimal odds must be greater than 1."
            )

        if expected_value <= self.minimum_expected_value:
            return []

        risk_selections = self._field(
            risk_control_result, "selections"
        )

        if not isinstance(risk_selections, (list, tuple)):
            raise FinalBettingDecisionError(
                "Risk-control result must contain a selections collection."
            )

        matching = [
            item
            for item in risk_selections
            if (
                self._field(item, "fixture_id") == fixture_id.strip()
                and self._field(item, "market") == market.strip()
                and self._field(item, "outcome") == outcome.strip()
            )
        ]

        if len(matching) != 1:
            return []

        approval = matching[0]

        if self._status(approval, "status") != "APPROVED":
            return []

        approved_stake = self._number(
            self._field(approval, "approved_stake"),
            "single approved_stake",
        )

        if approved_stake <= 0:
            return []

        return [
            FinalBettingDecision(
                decision_type="SINGLE",
                fixture_ids=(fixture_id.strip(),),
                market=market.strip(),
                outcome=outcome.strip(),
                decimal_odds=decimal_odds,
                expected_value=expected_value,
                approved_stake=approved_stake,
                status="APPROVED",
                reasons=[
                    "Best-market selection passed.",
                    "Opportunity screening status is QUALIFIED.",
                    "Matching Engine 041 risk approval confirmed.",
                    "Strategy and drawdown gates passed.",
                ],
            )
        ]

    def _accumulator_candidates(
        self,
        accumulator_result: Any,
        accumulator_risk_approvals: list[Any],
    ) -> list[FinalBettingDecision]:
        if accumulator_result is None:
            return []

        if not isinstance(accumulator_risk_approvals, list):
            raise FinalBettingDecisionError(
                "accumulator_risk_approvals must be a list."
            )

        construction_status = self._status(
            accumulator_result, "status"
        )

        if construction_status not in {
            "VALIDATED",
            "VALIDATED_WITH_REVIEWS",
        }:
            return []

        accumulators = self._field(
            accumulator_result, "accumulators"
        )

        if not isinstance(accumulators, list):
            raise FinalBettingDecisionError(
                "Accumulator result must contain an accumulators list."
            )

        decisions = []

        for index, accumulator in enumerate(accumulators):
            if self._status(accumulator, "status") != "VALIDATED":
                continue

            joint_probability = self._field(
                accumulator, "joint_probability"
            )

            if joint_probability is None:
                continue

            joint_probability = self._number(
                joint_probability,
                "accumulator joint_probability",
            )

            if not 0 < joint_probability <= 1:
                raise FinalBettingDecisionError(
                    "Accumulator joint probability must be in (0, 1]."
                )

            expected_value = self._number(
                self._field(accumulator, "expected_value"),
                "accumulator expected_value",
            )

            decimal_odds = self._number(
                self._field(accumulator, "combined_odds"),
                "accumulator combined_odds",
            )

            if decimal_odds <= 1:
                raise FinalBettingDecisionError(
                    "Accumulator combined odds must exceed 1."
                )

            if expected_value <= self.minimum_expected_value:
                continue

            legs = self._field(accumulator, "legs")

            if not isinstance(legs, list) or len(legs) < 2:
                continue

            fixture_ids = []

            for leg in legs:
                fixture_id = self._field(leg, "fixture_id")

                if not isinstance(fixture_id, str) or not fixture_id.strip():
                    raise FinalBettingDecisionError(
                        "Every accumulator leg requires a fixture_id."
                    )

                fixture_ids.append(fixture_id.strip())

            if len(set(fixture_ids)) != len(fixture_ids):
                continue

            matching_approvals = [
                item
                for item in accumulator_risk_approvals
                if self._field(item, "accumulator_index") == index
            ]

            if len(matching_approvals) != 1:
                continue

            approval = matching_approvals[0]

            if self._status(approval, "status") != "APPROVED":
                continue

            approved_stake = self._number(
                self._field(approval, "approved_stake"),
                "accumulator approved_stake",
            )

            if approved_stake <= 0:
                continue

            decisions.append(
                FinalBettingDecision(
                    decision_type="ACCUMULATOR",
                    fixture_ids=tuple(fixture_ids),
                    market="ACCUMULATOR",
                    outcome=f"{len(legs)}-LEG",
                    decimal_odds=decimal_odds,
                    expected_value=expected_value,
                    approved_stake=approved_stake,
                    status="APPROVED",
                    reasons=[
                        "Accumulator construction status is VALIDATED.",
                        "Explicit joint probability is available.",
                        "Accumulator expected value passed.",
                        "Separate accumulator risk approval confirmed.",
                        "Strategy and drawdown gates passed.",
                    ],
                )
            )

        return decisions

    def analyze(
        self,
        *,
        best_market_result: Any = None,
        single_fixture_id: str | None = None,
        risk_control_result: Any = None,
        accumulator_result: Any = None,
        accumulator_risk_approvals: list[Any] | None = None,
        strategy_status: str = "QUALIFIED",
        drawdown_status: str = "NORMAL",
    ) -> FinalBettingDecisionResult:
        if not isinstance(strategy_status, str):
            raise FinalBettingDecisionError(
                "strategy_status must be text."
            )

        if not isinstance(drawdown_status, str):
            raise FinalBettingDecisionError(
                "drawdown_status must be text."
            )

        strategy_status = strategy_status.strip().upper()
        drawdown_status = drawdown_status.strip().upper()

        if accumulator_risk_approvals is None:
            accumulator_risk_approvals = []

        gate_reasons = self._validate_strategy_and_drawdown(
            strategy_status,
            drawdown_status,
        )

        if gate_reasons:
            return FinalBettingDecisionResult(
                decisions=[],
                candidate_count=0,
                approved_count=0,
                rejected_count=0,
                strategy_status=strategy_status,
                drawdown_status=drawdown_status,
                status="NO_BET",
                warnings=gate_reasons,
            )

        candidates = []

        if best_market_result is not None:
            if risk_control_result is None:
                raise FinalBettingDecisionError(
                    "Single-market recommendations require a risk-control result."
                )

            candidates.extend(
                self._single_candidates(
                    best_market_result,
                    risk_control_result,
                    single_fixture_id or "",
                )
            )

        candidates.extend(
            self._accumulator_candidates(
                accumulator_result,
                accumulator_risk_approvals,
            )
        )

        candidates.sort(
            key=lambda item: (
                -item.expected_value,
                -item.approved_stake,
                item.decision_type,
                item.fixture_ids,
                item.market,
                item.outcome,
            )
        )

        approved = []
        rejected_count = 0
        used_fixtures: set[str] = set()

        for candidate in candidates:
            if len(approved) >= self.maximum_decisions:
                rejected_count += 1
                continue

            if used_fixtures.intersection(candidate.fixture_ids):
                rejected_count += 1
                continue

            approved.append(candidate)
            used_fixtures.update(candidate.fixture_ids)

        if not approved:
            status = "NO_BET"
            warnings = [
                "No recommendation passed every final decision gate."
            ]
        elif rejected_count:
            status = "APPROVED_WITH_EXCLUSIONS"
            warnings = [
                "Some otherwise approved candidates were excluded "
                "because of overlap or the maximum decision limit."
            ]
        else:
            status = "APPROVED"
            warnings = []

        return FinalBettingDecisionResult(
            decisions=approved,
            candidate_count=len(candidates),
            approved_count=len(approved),
            rejected_count=rejected_count,
            strategy_status=strategy_status,
            drawdown_status=drawdown_status,
            status=status,
            warnings=warnings,
        )
