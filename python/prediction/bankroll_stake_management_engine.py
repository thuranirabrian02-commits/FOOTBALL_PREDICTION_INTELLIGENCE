
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any


class BankrollStakeManagementError(ValueError):
    """Raised when bankroll or stake-management inputs are invalid."""


@dataclass
class StakeDecision:
    bet_type: str
    selection: str
    status: str
    method: str
    bankroll: float
    daily_exposure_before: float
    recommended_stake: float
    potential_profit: float
    decimal_odds: float
    estimated_probability: float
    expected_value: float
    raw_stake: float
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BankrollStakeManagementResult:
    decisions: list[StakeDecision]
    bankroll: float
    daily_exposure_before: float
    total_recommended_stake: float
    daily_exposure_after: float
    remaining_daily_exposure: float
    status: str
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "decisions": [
                decision.summary() for decision in self.decisions
            ],
            "bankroll": self.bankroll,
            "daily_exposure_before": self.daily_exposure_before,
            "total_recommended_stake": self.total_recommended_stake,
            "daily_exposure_after": self.daily_exposure_after,
            "remaining_daily_exposure": self.remaining_daily_exposure,
            "status": self.status,
            "warnings": list(self.warnings),
        }


class BankrollStakeManagementEngine:
    """
    Calculates stake recommendations without placing bets.

    Singles:
        Require a QUALIFIED betting opportunity.

    Accumulators:
        Require every leg to be QUALIFIED.
        Use the evaluator's explicit joint_probability.

    Daily exposure:
        Must be supplied by the caller from recorded bets.
    """

    METHODS = {
        "fixed_percentage",
        "fractional_kelly",
    }

    def __init__(
        self,
        *,
        fixed_stake_fraction: float = 0.01,
        kelly_fraction: float = 0.25,
        maximum_stake_fraction: float = 0.02,
        maximum_daily_exposure_fraction: float = 0.05,
        minimum_stake: float = 0.01,
    ) -> None:

        self.fixed_stake_fraction = self._bounded(
            fixed_stake_fraction,
            "fixed_stake_fraction",
            0.0,
            1.0,
            minimum_exclusive=True,
        )

        self.kelly_fraction = self._bounded(
            kelly_fraction,
            "kelly_fraction",
            0.0,
            1.0,
        )

        self.maximum_stake_fraction = self._bounded(
            maximum_stake_fraction,
            "maximum_stake_fraction",
            0.0,
            1.0,
            minimum_exclusive=True,
        )

        self.maximum_daily_exposure_fraction = self._bounded(
            maximum_daily_exposure_fraction,
            "maximum_daily_exposure_fraction",
            0.0,
            1.0,
            minimum_exclusive=True,
        )

        self.minimum_stake = self._positive(
            minimum_stake,
            "minimum_stake",
        )

        if (
            self.fixed_stake_fraction
            > self.maximum_stake_fraction
        ):
            raise BankrollStakeManagementError(
                "Fixed stake fraction cannot exceed maximum "
                "stake fraction."
            )

    @staticmethod
    def _number(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise BankrollStakeManagementError(
                f"{name} must be numeric."
            )

        result = float(value)

        if not isfinite(result):
            raise BankrollStakeManagementError(
                f"{name} must be finite."
            )

        return result

    @classmethod
    def _positive(cls, value: Any, name: str) -> float:
        result = cls._number(value, name)

        if result <= 0:
            raise BankrollStakeManagementError(
                f"{name} must be greater than zero."
            )

        return result

    @classmethod
    def _bounded(
        cls,
        value: Any,
        name: str,
        minimum: float,
        maximum: float,
        *,
        minimum_exclusive: bool = False,
    ) -> float:

        result = cls._number(value, name)

        valid_minimum = (
            result > minimum
            if minimum_exclusive
            else result >= minimum
        )

        if not valid_minimum or result > maximum:
            raise BankrollStakeManagementError(
                f"{name} must be within the permitted range."
            )

        return result

    def _validate_account(
        self,
        bankroll: float,
        daily_exposure: float,
    ) -> tuple[float, float, float]:

        balance = self._positive(
            bankroll,
            "bankroll",
        )

        exposure = self._number(
            daily_exposure,
            "daily_exposure",
        )

        if exposure < 0:
            raise BankrollStakeManagementError(
                "Daily exposure cannot be negative."
            )

        if exposure > balance:
            raise BankrollStakeManagementError(
                "Daily exposure cannot exceed bankroll."
            )

        daily_cap = (
            balance
            * self.maximum_daily_exposure_fraction
        )

        remaining = max(
            0.0,
            daily_cap - exposure,
        )

        return balance, exposure, remaining

    def _calculate_stake(
        self,
        *,
        bankroll: float,
        remaining_daily_cap: float,
        decimal_odds: float,
        probability: float,
        method: str,
    ) -> tuple[float, float, list[str]]:

        if method not in self.METHODS:
            raise BankrollStakeManagementError(
                f"Method must be one of {sorted(self.METHODS)}."
            )

        odds = self._positive(
            decimal_odds,
            "decimal_odds",
        )

        if odds <= 1:
            raise BankrollStakeManagementError(
                "Decimal odds must be greater than 1."
            )

        probability = self._bounded(
            probability,
            "probability",
            0.0,
            1.0,
        )

        reasons = []

        if method == "fixed_percentage":

            raw_stake = (
                bankroll * self.fixed_stake_fraction
            )

            reasons.append(
                "Fixed-percentage staking: "
                f"{self.fixed_stake_fraction:.2%} of bankroll."
            )

        else:

            net_odds = odds - 1.0

            full_kelly = max(
                0.0,
                (
                    probability * net_odds
                    - (1.0 - probability)
                ) / net_odds,
            )

            raw_stake = (
                bankroll
                * full_kelly
                * self.kelly_fraction
            )

            reasons.append(
                f"Fractional Kelly: {self.kelly_fraction:.2f} "
                "of the full Kelly stake."
            )

            if full_kelly == 0:
                reasons.append(
                    "Probability does not produce a positive "
                    "Kelly stake."
                )

        selection_cap = (
            bankroll * self.maximum_stake_fraction
        )

        permitted_stake = min(
            selection_cap,
            remaining_daily_cap,
        )

        stake = min(
            raw_stake,
            permitted_stake,
        )

        if raw_stake > permitted_stake:
            reasons.append(
                "Stake reduced by the selection or daily "
                "exposure limit."
            )

        if remaining_daily_cap <= 0:
            reasons.append(
                "Daily exposure limit has been reached."
            )

        if stake < self.minimum_stake:
            stake = 0.0
            reasons.append(
                "Calculated stake is below the minimum stake."
            )

        return round(stake, 2), raw_stake, reasons

    @staticmethod
    def _build_result(
        decisions: list[StakeDecision],
        bankroll: float,
        exposure_before: float,
        remaining_cap: float,
    ) -> BankrollStakeManagementResult:

        total = round(
            sum(
                decision.recommended_stake
                for decision in decisions
            ),
            2,
        )

        exposure_after = round(
            exposure_before + total,
            2,
        )

        return BankrollStakeManagementResult(
            decisions=decisions,
            bankroll=bankroll,
            daily_exposure_before=exposure_before,
            total_recommended_stake=total,
            daily_exposure_after=exposure_after,
            remaining_daily_exposure=round(
                max(0.0, remaining_cap - total),
                2,
            ),
            status=(
                "STAKE_RECOMMENDED"
                if total > 0
                else "NO_STAKE"
            ),
            warnings=[
                "Stake recommendations do not guarantee "
                "profitability.",
                "Update daily exposure using confirmed bets "
                "before calculating further recommendations.",
                "This engine does not place bets.",
            ],
        )

    def analyze_single(
        self,
        opportunity: Any,
        *,
        bankroll: float,
        daily_exposure: float = 0.0,
        method: str = "fixed_percentage",
    ) -> BankrollStakeManagementResult:

        balance, exposure, remaining = (
            self._validate_account(
                bankroll,
                daily_exposure,
            )
        )

        market = getattr(
            opportunity,
            "market",
            "unknown",
        )

        outcome = getattr(
            opportunity,
            "outcome",
            "unknown",
        )

        odds = self._positive(
            getattr(opportunity, "decimal_odds", None),
            "decimal_odds",
        )

        probability = self._bounded(
            getattr(opportunity, "model_probability", None),
            "model_probability",
            0.0,
            1.0,
        )

        expected_value = self._number(
            getattr(opportunity, "expected_value", None),
            "expected_value",
        )

        opportunity_status = getattr(
            opportunity,
            "status",
            None,
        )

        reasons = []
        stake = 0.0
        raw_stake = 0.0
        decision_status = "BLOCKED"

        if opportunity_status != "QUALIFIED":

            reasons.append(
                f"Opportunity status is {opportunity_status!r}. "
                "Only QUALIFIED opportunities may receive stakes."
            )

        elif expected_value <= 0:

            reasons.append(
                "Expected value is not positive."
            )

        else:

            stake, raw_stake, reasons = (
                self._calculate_stake(
                    bankroll=balance,
                    remaining_daily_cap=remaining,
                    decimal_odds=odds,
                    probability=probability,
                    method=method,
                )
            )

            decision_status = (
                "STAKE_RECOMMENDED"
                if stake > 0
                else "NO_STAKE"
            )

        decision = StakeDecision(
            bet_type="single",
            selection=f"{market}/{outcome}",
            status=decision_status,
            method=method,
            bankroll=balance,
            daily_exposure_before=exposure,
            recommended_stake=stake,
            potential_profit=round(
                stake * (odds - 1.0),
                2,
            ),
            decimal_odds=odds,
            estimated_probability=probability,
            expected_value=expected_value,
            raw_stake=raw_stake,
            reasons=reasons,
        )

        return self._build_result(
            [decision],
            balance,
            exposure,
            remaining,
        )

    def analyze_opportunities(
        self,
        opportunities: list[Any],
        *,
        bankroll: float,
        daily_exposure: float = 0.0,
        method: str = "fixed_percentage",
    ) -> BankrollStakeManagementResult:
        """
        Evaluate multiple singles while sharing one daily exposure cap.

        Recommendations are allocated sequentially in input order.
        """

        balance, exposure, remaining = (
            self._validate_account(
                bankroll,
                daily_exposure,
            )
        )

        if not isinstance(opportunities, list):
            raise BankrollStakeManagementError(
                "opportunities must be a list."
            )

        decisions = []
        proposed_exposure = exposure

        for opportunity in opportunities:

            result = self.analyze_single(
                opportunity,
                bankroll=balance,
                daily_exposure=proposed_exposure,
                method=method,
            )

            decision = result.decisions[0]
            decisions.append(decision)

            proposed_exposure += (
                decision.recommended_stake
            )

        return self._build_result(
            decisions,
            balance,
            exposure,
            remaining,
        )

    def analyze_accumulator(
        self,
        accumulator: Any,
        screening_result: Any,
        *,
        bankroll: float,
        daily_exposure: float = 0.0,
        method: str = "fixed_percentage",
    ) -> BankrollStakeManagementResult:

        balance, exposure, remaining = (
            self._validate_account(
                bankroll,
                daily_exposure,
            )
        )

        legs = getattr(
            accumulator,
            "legs",
            None,
        )

        if not isinstance(legs, list) or len(legs) < 2:
            raise BankrollStakeManagementError(
                "Accumulator must contain at least two legs."
            )

        opportunities = getattr(
            screening_result,
            "opportunities",
            None,
        )

        if not isinstance(opportunities, dict):
            raise BankrollStakeManagementError(
                "Screening result must contain an "
                "opportunities dictionary."
            )

        unqualified = []

        for leg in legs:

            market = getattr(leg, "market", None)
            outcome = getattr(leg, "outcome", None)

            market_opportunities = opportunities.get(
                market,
                {},
            )

            opportunity = (
                market_opportunities.get(outcome)
                if isinstance(market_opportunities, dict)
                else None
            )

            if (
                opportunity is None
                or getattr(opportunity, "status", None)
                != "QUALIFIED"
            ):
                unqualified.append(
                    f"{market}/{outcome}"
                )

        odds = self._positive(
            getattr(
                accumulator,
                "combined_odds",
                None,
            ),
            "combined_odds",
        )

        if odds <= 1:
            raise BankrollStakeManagementError(
                "Combined odds must be greater than 1."
            )

        # This is the evaluator's actual joint probability.
        # Do not replace it with multiplication of leg probabilities.
        joint_probability = self._bounded(
            getattr(
                accumulator,
                "joint_probability",
                None,
            ),
            "joint_probability",
            0.0,
            1.0,
        )

        expected_value = self._number(
            getattr(
                accumulator,
                "expected_value",
                None,
            ),
            "expected_value",
        )

        reasons = []
        stake = 0.0
        raw_stake = 0.0
        decision_status = "BLOCKED"

        if unqualified:

            reasons.append(
                "Accumulator contains non-QUALIFIED legs: "
                + ", ".join(unqualified)
            )

        elif (
            expected_value <= 0
            or getattr(
                accumulator,
                "value_status",
                None,
            ) != "positive"
        ):

            reasons.append(
                "Accumulator value assessment is not positive."
            )

        else:

            stake, raw_stake, reasons = (
                self._calculate_stake(
                    bankroll=balance,
                    remaining_daily_cap=remaining,
                    decimal_odds=odds,
                    probability=joint_probability,
                    method=method,
                )
            )

            reasons.append(
                "Stake calculation uses the explicit "
                "joint_probability supplied by the accumulator "
                "evaluator."
            )

            decision_status = (
                "STAKE_RECOMMENDED"
                if stake > 0
                else "NO_STAKE"
            )

        selection = " | ".join(
            f"{getattr(leg, 'market', '?')}/"
            f"{getattr(leg, 'outcome', '?')}"
            for leg in legs
        )

        decision = StakeDecision(
            bet_type="accumulator",
            selection=selection,
            status=decision_status,
            method=method,
            bankroll=balance,
            daily_exposure_before=exposure,
            recommended_stake=stake,
            potential_profit=round(
                stake * (odds - 1.0),
                2,
            ),
            decimal_odds=odds,
            estimated_probability=joint_probability,
            expected_value=expected_value,
            raw_stake=raw_stake,
            reasons=reasons,
        )

        return self._build_result(
            [decision],
            balance,
            exposure,
            remaining,
        )
