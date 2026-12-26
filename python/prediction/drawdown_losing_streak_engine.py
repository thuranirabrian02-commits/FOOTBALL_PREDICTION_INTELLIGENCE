
"""Historical bankroll drawdown and losing-streak risk analysis."""

from dataclasses import dataclass
import math
from typing import Any


class DrawdownLosingStreakError(ValueError):
    """Raised when drawdown analysis input is invalid."""


@dataclass(frozen=True)
class DrawdownPoint:
    bet_id: str
    bankroll: float
    peak_bankroll: float
    drawdown_amount: float
    drawdown_percentage: float
    settlement: str


@dataclass(frozen=True)
class DrawdownLosingStreakResult:
    starting_bankroll: float
    ending_bankroll: float
    peak_bankroll: float
    current_drawdown_amount: float
    current_drawdown_percentage: float
    maximum_drawdown_amount: float
    maximum_drawdown_percentage: float
    current_losing_streak: int
    longest_losing_streak: int
    settled_bet_count: int
    wins: int
    losses: int
    voids: int
    risk_status: str
    reasons: list[str]
    equity_curve: list[DrawdownPoint]
    warnings: list[str]


class DrawdownLosingStreakEngine:
    """Analyse historical drawdown and consecutive settled losses.

    Input records must be ordered oldest first.

    Only SETTLED records affect the bankroll. WON returns stake multiplied
    by decimal odds, LOST returns zero, and VOID returns the original stake.

    Risk status is based on the current drawdown and current losing streak.
    Maximum historical drawdown and longest losing streak are reported
    separately and do not permanently trigger a STOP status.
    """

    VALID_STATUSES = {"APPROVED", "PLACED", "SETTLED", "CANCELLED"}
    VALID_SETTLEMENTS = {"WON", "LOST", "VOID"}

    def __init__(
        self,
        *,
        warning_drawdown_percentage: float = 0.05,
        restricted_drawdown_percentage: float = 0.10,
        stop_drawdown_percentage: float = 0.15,
        warning_losing_streak: int = 3,
        restricted_losing_streak: int = 5,
        stop_losing_streak: int = 7,
    ) -> None:
        thresholds = (
            warning_drawdown_percentage,
            restricted_drawdown_percentage,
            stop_drawdown_percentage,
        )

        for value in thresholds:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 < value <= 1
            ):
                raise DrawdownLosingStreakError(
                    "Drawdown thresholds must be finite numbers above 0 and at most 1."
                )

        if not (
            warning_drawdown_percentage
            < restricted_drawdown_percentage
            < stop_drawdown_percentage
        ):
            raise DrawdownLosingStreakError(
                "Drawdown thresholds must be strictly increasing."
            )

        streak_thresholds = (
            warning_losing_streak,
            restricted_losing_streak,
            stop_losing_streak,
        )

        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 1
            for value in streak_thresholds
        ):
            raise DrawdownLosingStreakError(
                "Losing-streak thresholds must be positive integers."
            )

        if not (
            warning_losing_streak
            < restricted_losing_streak
            < stop_losing_streak
        ):
            raise DrawdownLosingStreakError(
                "Losing-streak thresholds must be strictly increasing."
            )

        self.warning_drawdown_percentage = float(
            warning_drawdown_percentage
        )
        self.restricted_drawdown_percentage = float(
            restricted_drawdown_percentage
        )
        self.stop_drawdown_percentage = float(
            stop_drawdown_percentage
        )

        self.warning_losing_streak = warning_losing_streak
        self.restricted_losing_streak = restricted_losing_streak
        self.stop_losing_streak = stop_losing_streak

    @staticmethod
    def _number(value: Any, field: str) -> float:
        if isinstance(value, bool):
            raise DrawdownLosingStreakError(
                f"{field} must be a finite number."
            )

        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise DrawdownLosingStreakError(
                f"{field} must be a finite number."
            ) from exc

        if not math.isfinite(result):
            raise DrawdownLosingStreakError(
                f"{field} must be a finite number."
            )

        return result

    @staticmethod
    def _text(value: Any, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise DrawdownLosingStreakError(
                f"{field} must be a non-empty string."
            )
        return value.strip()

    def analyze(
        self,
        bets: list[Any],
        *,
        starting_bankroll: float,
    ) -> DrawdownLosingStreakResult:
        if not isinstance(bets, list):
            raise DrawdownLosingStreakError(
                "bets must be supplied as a list."
            )

        starting_bankroll = self._number(
            starting_bankroll,
            "starting_bankroll",
        )

        if starting_bankroll <= 0:
            raise DrawdownLosingStreakError(
                "starting_bankroll must be greater than zero."
            )

        seen_ids: set[str] = set()
        settled_records: list[tuple[str, str, float, float]] = []

        for index, bet in enumerate(bets):
            bet_id = self._text(
                getattr(bet, "bet_id", None),
                f"bets[{index}].bet_id",
            )

            if bet_id in seen_ids:
                raise DrawdownLosingStreakError(
                    f"Duplicate bet_id: {bet_id}."
                )
            seen_ids.add(bet_id)

            status = self._text(
                getattr(bet, "status", None),
                f"bets[{index}].status",
            ).upper()

            if status not in self.VALID_STATUSES:
                raise DrawdownLosingStreakError(
                    f"Unsupported bet status: {status}."
                )

            if status != "SETTLED":
                continue

            settlement = self._text(
                getattr(bet, "settlement", None),
                f"bets[{index}].settlement",
            ).upper()

            if settlement not in self.VALID_SETTLEMENTS:
                raise DrawdownLosingStreakError(
                    f"Unsupported settlement: {settlement}."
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
                raise DrawdownLosingStreakError(
                    f"Bet {bet_id} stake must be greater than zero."
                )

            if odds <= 1:
                raise DrawdownLosingStreakError(
                    f"Bet {bet_id} decimal odds must be greater than 1."
                )

            settled_records.append(
                (bet_id, settlement, stake, odds)
            )

        bankroll = starting_bankroll
        peak_bankroll = starting_bankroll
        maximum_drawdown_amount = 0.0
        maximum_drawdown_percentage = 0.0

        current_losing_streak = 0
        longest_losing_streak = 0

        wins = 0
        losses = 0
        voids = 0

        equity_curve: list[DrawdownPoint] = []

        for bet_id, settlement, stake, odds in settled_records:
            if settlement == "WON":
                bankroll += stake * (odds - 1)
                wins += 1
                current_losing_streak = 0

            elif settlement == "LOST":
                bankroll -= stake
                losses += 1
                current_losing_streak += 1
                longest_losing_streak = max(
                    longest_losing_streak,
                    current_losing_streak,
                )

            else:
                # A void returns the original stake. Since the stake
                # was not deducted here, the bankroll remains unchanged.
                voids += 1

            peak_bankroll = max(peak_bankroll, bankroll)

            drawdown_amount = max(0.0, peak_bankroll - bankroll)
            drawdown_percentage = (
                drawdown_amount / peak_bankroll
                if peak_bankroll > 0
                else 0.0
            )

            maximum_drawdown_amount = max(
                maximum_drawdown_amount,
                drawdown_amount,
            )
            maximum_drawdown_percentage = max(
                maximum_drawdown_percentage,
                drawdown_percentage,
            )

            equity_curve.append(
                DrawdownPoint(
                    bet_id=bet_id,
                    bankroll=bankroll,
                    peak_bankroll=peak_bankroll,
                    drawdown_amount=drawdown_amount,
                    drawdown_percentage=drawdown_percentage,
                    settlement=settlement,
                )
            )

        current_drawdown_amount = max(
            0.0,
            peak_bankroll - bankroll,
        )
        current_drawdown_percentage = (
            current_drawdown_amount / peak_bankroll
            if peak_bankroll > 0
            else 0.0
        )

        reasons: list[str] = []
        warnings: list[str] = []

        risk_levels = {
            "NORMAL": 0,
            "WARNING": 1,
            "RESTRICTED": 2,
            "STOP": 3,
        }
        risk_status = "NORMAL"

        def escalate(status: str, reason: str) -> None:
            nonlocal risk_status

            if risk_levels[status] > risk_levels[risk_status]:
                risk_status = status

            reasons.append(reason)

        if current_drawdown_percentage >= self.stop_drawdown_percentage:
            escalate(
                "STOP",
                "Current drawdown has reached the stop threshold.",
            )
        elif (
            current_drawdown_percentage
            >= self.restricted_drawdown_percentage
        ):
            escalate(
                "RESTRICTED",
                "Current drawdown has reached the restricted threshold.",
            )
        elif (
            current_drawdown_percentage
            >= self.warning_drawdown_percentage
        ):
            escalate(
                "WARNING",
                "Current drawdown has reached the warning threshold.",
            )

        if current_losing_streak >= self.stop_losing_streak:
            escalate(
                "STOP",
                "Current losing streak has reached the stop threshold.",
            )
        elif (
            current_losing_streak
            >= self.restricted_losing_streak
        ):
            escalate(
                "RESTRICTED",
                "Current losing streak has reached the restricted threshold.",
            )
        elif (
            current_losing_streak
            >= self.warning_losing_streak
        ):
            escalate(
                "WARNING",
                "Current losing streak has reached the warning threshold.",
            )

        if not settled_records:
            warnings.append(
                "No settled bets were available for historical risk analysis."
            )

        warnings.append(
            "Input records must be ordered oldest first for valid streak and drawdown calculations."
        )
        warnings.append(
            "This engine analyses historical risk; it does not place bets or guarantee future protection."
        )

        return DrawdownLosingStreakResult(
            starting_bankroll=starting_bankroll,
            ending_bankroll=bankroll,
            peak_bankroll=peak_bankroll,
            current_drawdown_amount=current_drawdown_amount,
            current_drawdown_percentage=current_drawdown_percentage,
            maximum_drawdown_amount=maximum_drawdown_amount,
            maximum_drawdown_percentage=maximum_drawdown_percentage,
            current_losing_streak=current_losing_streak,
            longest_losing_streak=longest_losing_streak,
            settled_bet_count=len(settled_records),
            wins=wins,
            losses=losses,
            voids=voids,
            risk_status=risk_status,
            reasons=reasons,
            equity_curve=equity_curve,
            warnings=warnings,
        )
