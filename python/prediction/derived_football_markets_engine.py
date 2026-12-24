
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

import numpy as np


class DerivedFootballMarketsError(Exception):
    """Raised when derived football markets cannot be calculated."""


@dataclass
class DerivedFootballMarketsResult:
    """Market probabilities derived from a joint scoreline distribution."""

    double_chance: dict[str, float]
    draw_no_bet: dict[str, float]
    exact_scores: dict[str, float]
    winning_goal_margin: dict[str, float]
    team_totals: dict[str, dict[str, float]]
    total_goals: dict[str, float]
    european_handicap: dict[str, dict[str, float]]
    asian_handicap: dict[str, dict[str, float]]
    probability_mass_covered: float
    scoreline_count: int
    warnings: list[str]

    def summary(self) -> dict[str, Any]:
        return asdict(self)


class DerivedFootballMarketsEngine:
    """
    Derives football markets exclusively from a joint scoreline distribution.

    Scoreline keys use the format "home_goals-away_goals".

    Asian handicap quarter lines are settled as two equal half-stakes.
    The result distinguishes full wins, half wins, pushes, half losses,
    and full losses.
    """

    DEFAULT_TEAM_GOAL_LINES = (0.5, 1.5, 2.5, 3.5)
    DEFAULT_TOTAL_GOAL_LINES = (1.5, 2.5, 3.5, 4.5)
    DEFAULT_EUROPEAN_HANDICAP_LINES = (-2, -1, 0, 1, 2)
    DEFAULT_ASIAN_HANDICAP_LINES = (-2.0, -1.5, -1.0, -0.5, 0.0,
                                    0.5, 1.0, 1.5, 2.0)

    def __init__(self, probability_tolerance: float = 1e-5) -> None:
        if (
            isinstance(probability_tolerance, bool)
            or not isinstance(probability_tolerance, (int, float))
            or not isfinite(float(probability_tolerance))
            or not 0 < float(probability_tolerance) < 0.01
        ):
            raise DerivedFootballMarketsError(
                "probability_tolerance must be between 0 and 0.01."
            )

        self.probability_tolerance = float(probability_tolerance)

    @staticmethod
    def _format_line(line: float) -> str:
        value = float(line)
        if value == 0:
            return "0"
        if value > 0:
            return f"+{value:g}"
        return f"{value:g}"

    @staticmethod
    def _line_key(line: float) -> str:
        return str(float(line)).replace("-", "m").replace(".", "_")

    @staticmethod
    def _validate_lines(
        lines: Any,
        description: str,
        *,
        integer_only: bool = False,
        quarter_steps: bool = False,
    ) -> tuple[float, ...]:
        try:
            values = tuple(lines)
        except TypeError as exc:
            raise DerivedFootballMarketsError(
                f"{description} must be an iterable of numeric lines."
            ) from exc

        result: list[float] = []

        for raw in values:
            if isinstance(raw, bool):
                raise DerivedFootballMarketsError(
                    f"{description} contains an invalid line."
                )

            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise DerivedFootballMarketsError(
                    f"{description} contains a non-numeric line."
                ) from exc

            if not isfinite(value) or abs(value) > 20:
                raise DerivedFootballMarketsError(
                    f"{description} contains a non-finite or unsupported line."
                )

            if integer_only and not np.isclose(value, round(value)):
                raise DerivedFootballMarketsError(
                    f"{description} must contain whole-number lines."
                )

            if quarter_steps and not np.isclose(value * 4, round(value * 4)):
                raise DerivedFootballMarketsError(
                    f"{description} must use quarter-goal increments."
                )

            result.append(value)

        if len(set(result)) != len(result):
            raise DerivedFootballMarketsError(
                f"{description} cannot contain duplicate lines."
            )

        return tuple(result)

    def _validate_scorelines(
        self,
        scoreline_probabilities: Any,
    ) -> tuple[dict[tuple[int, int], float], float]:
        if not isinstance(scoreline_probabilities, dict):
            raise DerivedFootballMarketsError(
                "scoreline_probabilities must be a dictionary."
            )

        if not scoreline_probabilities:
            raise DerivedFootballMarketsError(
                "scoreline_probabilities cannot be empty."
            )

        parsed: dict[tuple[int, int], float] = {}

        for scoreline, raw_probability in scoreline_probabilities.items():
            if not isinstance(scoreline, str):
                raise DerivedFootballMarketsError(
                    "Every scoreline key must be a string."
                )

            parts = scoreline.split("-")

            if len(parts) != 2:
                raise DerivedFootballMarketsError(
                    f"Invalid scoreline format: {scoreline!r}."
                )

            try:
                home_goals = int(parts[0])
                away_goals = int(parts[1])
            except (TypeError, ValueError) as exc:
                raise DerivedFootballMarketsError(
                    f"Invalid scoreline format: {scoreline!r}."
                ) from exc

            if (
                home_goals < 0
                or away_goals < 0
                or str(home_goals) != parts[0]
                or str(away_goals) != parts[1]
            ):
                raise DerivedFootballMarketsError(
                    f"Invalid scoreline format: {scoreline!r}."
                )

            try:
                probability = float(raw_probability)
            except (TypeError, ValueError) as exc:
                raise DerivedFootballMarketsError(
                    f"Invalid probability for scoreline {scoreline!r}."
                ) from exc

            if (
                not isfinite(probability)
                or probability < 0
                or probability > 1
            ):
                raise DerivedFootballMarketsError(
                    f"Invalid probability for scoreline {scoreline!r}."
                )

            parsed[(home_goals, away_goals)] = probability

        mass = float(sum(parsed.values()))

        if not isfinite(mass) or not np.isclose(
            mass,
            1.0,
            atol=self.probability_tolerance,
        ):
            raise DerivedFootballMarketsError(
                f"Scoreline probabilities must sum to 1; got {mass:.8f}."
            )

        # Correct only tiny floating-point drift, never a materially
        # incomplete scoreline distribution.
        parsed = {
            score: probability / mass
            for score, probability in parsed.items()
        }

        return parsed, mass

    @staticmethod
    def _sum_where(
        scorelines: dict[tuple[int, int], float],
        condition: Any,
    ) -> float:
        return float(
            sum(
                probability
                for (home, away), probability in scorelines.items()
                if condition(home, away)
            )
        )

    def _team_totals(
        self,
        scorelines: dict[tuple[int, int], float],
        lines: tuple[float, ...],
    ) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {
            "home": {},
            "away": {},
        }

        for team in ("home", "away"):
            for line in lines:
                over = self._sum_where(
                    scorelines,
                    lambda home, away, t=team, l=line: (
                        (home if t == "home" else away) > l
                    ),
                )
                under = self._sum_where(
                    scorelines,
                    lambda home, away, t=team, l=line: (
                        (home if t == "home" else away) < l
                    ),
                )
                push = max(0.0, 1.0 - over - under)

                suffix = self._line_key(line)
                result[team][f"over_{suffix}"] = over
                result[team][f"under_{suffix}"] = under

                if push > self.probability_tolerance:
                    result[team][f"push_{suffix}"] = push

        return result

    def _total_goals(
        self,
        scorelines: dict[tuple[int, int], float],
        lines: tuple[float, ...],
    ) -> dict[str, float]:
        result: dict[str, float] = {}

        for line in lines:
            over = self._sum_where(
                scorelines,
                lambda home, away, l=line: home + away > l,
            )
            under = self._sum_where(
                scorelines,
                lambda home, away, l=line: home + away < l,
            )
            push = max(0.0, 1.0 - over - under)

            suffix = self._line_key(line)
            result[f"over_{suffix}"] = over
            result[f"under_{suffix}"] = under

            if push > self.probability_tolerance:
                result[f"push_{suffix}"] = push

        return result

    def _european_handicap(
        self,
        scorelines: dict[tuple[int, int], float],
        lines: tuple[float, ...],
    ) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}

        for side in ("home", "away"):
            for line in lines:
                home_win = 0.0
                draw = 0.0
                away_win = 0.0

                for (home, away), probability in scorelines.items():
                    adjusted_difference = (
                        home - away + line
                        if side == "home"
                        else away - home + line
                    )

                    if adjusted_difference > 0:
                        home_win += probability
                    elif adjusted_difference < 0:
                        away_win += probability
                    else:
                        draw += probability

                key = f"{side}_{self._format_line(line)}"
                result[key] = {
                    "home_win": float(home_win),
                    "draw": float(draw),
                    "away_win": float(away_win),
                }

        return result

    @staticmethod
    def _single_asian_bet(
        adjusted_difference: float,
    ) -> str:
        if adjusted_difference > 0:
            return "win"
        if adjusted_difference < 0:
            return "loss"
        return "push"

    @staticmethod
    def _quarter_components(line: float) -> tuple[float, ...]:
        """
        Split quarter lines into two equal stakes on adjacent half lines.

        Examples:
            -0.25 -> 0.0 and -0.5
            +0.25 -> 0.0 and +0.5
            -0.75 -> -0.5 and -1.0
        """
        if np.isclose(line * 2, round(line * 2)):
            return (line,)

        lower = np.floor(line * 2) / 2
        upper = lower + 0.5
        return (float(lower), float(upper))

    def _asian_handicap(
        self,
        scorelines: dict[tuple[int, int], float],
        lines: tuple[float, ...],
    ) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}

        categories = ("win", "half_win", "push", "half_loss", "loss")

        for side in ("home", "away"):
            for line in lines:
                outcomes = {category: 0.0 for category in categories}
                components = self._quarter_components(line)

                for (home, away), probability in scorelines.items():
                    base_difference = (
                        home - away if side == "home" else away - home
                    )

                    settlements = [
                        self._single_asian_bet(base_difference + component)
                        for component in components
                    ]

                    if len(settlements) == 1:
                        category = settlements[0]
                    else:
                        counts = {
                            item: settlements.count(item)
                            for item in ("win", "push", "loss")
                        }

                        if counts["win"] == 2:
                            category = "win"
                        elif counts["loss"] == 2:
                            category = "loss"
                        elif counts["push"] == 2:
                            category = "push"
                        elif counts["win"] == 1 and counts["push"] == 1:
                            category = "half_win"
                        elif counts["loss"] == 1 and counts["push"] == 1:
                            category = "half_loss"
                        elif counts["win"] == 1 and counts["loss"] == 1:
                            # Equal winning and losing half-stakes have
                            # zero net result, but are not a push.
                            category = "half_win"
                        else:
                            raise DerivedFootballMarketsError(
                                "Could not classify Asian handicap settlement."
                            )

                    outcomes[category] += probability

                key = f"{side}_{self._format_line(line)}"
                result[key] = {
                    category: float(outcomes[category])
                    for category in categories
                }

        return result

    def analyze(
        self,
        scoreline_probabilities: dict[str, float],
        *,
        team_goal_lines: Any = DEFAULT_TEAM_GOAL_LINES,
        total_goal_lines: Any = DEFAULT_TOTAL_GOAL_LINES,
        european_handicap_lines: Any = DEFAULT_EUROPEAN_HANDICAP_LINES,
        asian_handicap_lines: Any = DEFAULT_ASIAN_HANDICAP_LINES,
    ) -> DerivedFootballMarketsResult:
        """Calculate all supported markets from scoreline probabilities."""
        scorelines, mass = self._validate_scorelines(
            scoreline_probabilities
        )

        team_lines = self._validate_lines(
            team_goal_lines,
            "team_goal_lines",
        )
        total_lines = self._validate_lines(
            total_goal_lines,
            "total_goal_lines",
        )
        european_lines = self._validate_lines(
            european_handicap_lines,
            "european_handicap_lines",
            integer_only=True,
        )
        asian_lines = self._validate_lines(
            asian_handicap_lines,
            "asian_handicap_lines",
            quarter_steps=True,
        )

        home_win = self._sum_where(
            scorelines, lambda home, away: home > away
        )
        draw = self._sum_where(
            scorelines, lambda home, away: home == away
        )
        away_win = self._sum_where(
            scorelines, lambda home, away: home < away
        )

        double_chance = {
            "1X": home_win + draw,
            "X2": draw + away_win,
            "12": home_win + away_win,
        }

        non_draw_probability = home_win + away_win

        draw_no_bet = {
            "home_win": home_win,
            "draw": draw,
            "away_win": away_win,
            "home_win_conditional": (
                home_win / non_draw_probability
                if non_draw_probability > 0 else 0.0
            ),
            "away_win_conditional": (
                away_win / non_draw_probability
                if non_draw_probability > 0 else 0.0
            ),
        }

        max_margin = max(
            abs(home - away)
            for home, away in scorelines
        )

        winning_goal_margin: dict[str, float] = {}

        for margin in range(1, max_margin + 1):
            winning_goal_margin[f"home_by_{margin}"] = (
                self._sum_where(
                    scorelines,
                    lambda home, away, m=margin: home - away == m,
                )
            )

        winning_goal_margin["draw"] = draw

        for margin in range(1, max_margin + 1):
            winning_goal_margin[f"away_by_{margin}"] = (
                self._sum_where(
                    scorelines,
                    lambda home, away, m=margin: away - home == m,
                )
            )

        warnings: list[str] = []

        if max_margin == 0:
            warnings.append(
                "The supplied scoreline distribution contains draws only."
            )

        return DerivedFootballMarketsResult(
            double_chance=double_chance,
            draw_no_bet=draw_no_bet,
            exact_scores={
                f"{home}-{away}": probability
                for (home, away), probability in scorelines.items()
            },
            winning_goal_margin=winning_goal_margin,
            team_totals=self._team_totals(scorelines, team_lines),
            total_goals=self._total_goals(scorelines, total_lines),
            european_handicap=self._european_handicap(
                scorelines,
                european_lines,
            ),
            asian_handicap=self._asian_handicap(
                scorelines,
                asian_lines,
            ),
            probability_mass_covered=mass,
            scoreline_count=len(scorelines),
            warnings=warnings,
        )
