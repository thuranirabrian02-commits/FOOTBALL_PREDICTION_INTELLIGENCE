
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


class JointOutcomeProbabilityError(ValueError):
    """Raised when scoreline or selection inputs are invalid."""


@dataclass
class JointOutcomeProbabilityResult:
    leg_probabilities: list[float]
    joint_probability: float
    independent_probability_estimate: float
    correlation_adjustment: float
    correlation_status: str
    scoreline_count: int
    probability_mass_covered: float
    qualifying_scoreline_count: int
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return asdict(self)


class JointOutcomeProbabilityEngine:
    """
    Calculates the probability that all selections from one fixture win.

    Supported selection formats:

    1X2:
        {"market": "1X2", "outcome": "home"}
        {"market": "1X2", "outcome": "draw"}
        {"market": "1X2", "outcome": "away"}

    Double chance:
        {"market": "double_chance", "outcome": "1X"}
        {"market": "double_chance", "outcome": "X2"}
        {"market": "double_chance", "outcome": "12"}

    BTTS:
        {"market": "BTTS", "outcome": "yes"}
        {"market": "BTTS", "outcome": "no"}

    Total goals:
        {"market": "total_goals", "outcome": "over", "line": 2.5}
        {"market": "total_goals", "outcome": "under", "line": 2.5}

    Team total:
        {
            "market": "team_total",
            "team": "home",
            "outcome": "over",
            "line": 1.5,
        }

    Exact score:
        {"market": "exact_score", "outcome": "2-1"}

    All probabilities are derived from the supplied joint scoreline
    distribution. No independence assumption is used to calculate
    the actual joint probability.
    """

    def __init__(
        self,
        *,
        probability_tolerance: float = 1e-9,
    ) -> None:
        self.probability_tolerance = float(probability_tolerance)

        if (
            not np.isfinite(self.probability_tolerance)
            or self.probability_tolerance <= 0
        ):
            raise JointOutcomeProbabilityError(
                "probability_tolerance must be finite and positive."
            )

    @staticmethod
    def _parse_scoreline(scoreline: Any) -> tuple[int, int]:
        if not isinstance(scoreline, str):
            raise JointOutcomeProbabilityError(
                "Scoreline keys must be strings such as '2-1'."
            )

        parts = scoreline.strip().split("-")

        if len(parts) != 2:
            raise JointOutcomeProbabilityError(
                f"Invalid scoreline format: {scoreline!r}."
            )

        try:
            home_goals = int(parts[0])
            away_goals = int(parts[1])
        except (TypeError, ValueError) as exc:
            raise JointOutcomeProbabilityError(
                f"Invalid scoreline format: {scoreline!r}."
            ) from exc

        if home_goals < 0 or away_goals < 0:
            raise JointOutcomeProbabilityError(
                "Scoreline goals cannot be negative."
            )

        if f"{home_goals}-{away_goals}" != scoreline.strip():
            raise JointOutcomeProbabilityError(
                f"Scoreline must use canonical integer format: {scoreline!r}."
            )

        return home_goals, away_goals

    def _validate_scoreline_probabilities(
        self,
        scoreline_probabilities: dict[str, Any],
    ) -> dict[str, tuple[int, int, float]]:
        if (
            not isinstance(scoreline_probabilities, dict)
            or not scoreline_probabilities
        ):
            raise JointOutcomeProbabilityError(
                "scoreline_probabilities must be a non-empty dictionary."
            )

        validated: dict[str, tuple[int, int, float]] = {}

        for scoreline, raw_probability in scoreline_probabilities.items():
            home_goals, away_goals = self._parse_scoreline(scoreline)

            try:
                probability = float(raw_probability)
            except (TypeError, ValueError) as exc:
                raise JointOutcomeProbabilityError(
                    f"Probability for {scoreline} must be numeric."
                ) from exc

            if (
                not np.isfinite(probability)
                or probability < 0
                or probability > 1
            ):
                raise JointOutcomeProbabilityError(
                    f"Probability for {scoreline} must be finite "
                    "and between 0 and 1."
                )

            validated[scoreline] = (
                home_goals,
                away_goals,
                probability,
            )

        total = sum(item[2] for item in validated.values())

        if not np.isclose(
            total,
            1.0,
            atol=self.probability_tolerance,
            rtol=0.0,
        ):
            raise JointOutcomeProbabilityError(
                "Scoreline probabilities must sum to 1. "
                f"Received {total:.12f}."
            )

        return validated

    @staticmethod
    def _validate_selection_text(
        selection: dict[str, Any],
        field_name: str,
    ) -> str:
        value = selection.get(field_name)

        if not isinstance(value, str) or not value.strip():
            raise JointOutcomeProbabilityError(
                f"Selection field '{field_name}' must be a non-empty string."
            )

        return value.strip().lower()

    @staticmethod
    def _validate_line(selection: dict[str, Any]) -> float:
        try:
            line = float(selection.get("line"))
        except (TypeError, ValueError) as exc:
            raise JointOutcomeProbabilityError(
                "Selections requiring a line must provide a numeric line."
            ) from exc

        if not np.isfinite(line) or line < 0:
            raise JointOutcomeProbabilityError(
                "Selection line must be finite and non-negative."
            )

        return line

    def _selection_wins(
        self,
        selection: dict[str, Any],
        home_goals: int,
        away_goals: int,
    ) -> bool:
        market = self._validate_selection_text(
            selection, "market"
        )
        outcome = self._validate_selection_text(
            selection, "outcome"
        )

        total_goals = home_goals + away_goals

        if market == "1x2":
            if outcome == "home":
                return home_goals > away_goals
            if outcome == "draw":
                return home_goals == away_goals
            if outcome == "away":
                return home_goals < away_goals

            raise JointOutcomeProbabilityError(
                "1X2 outcome must be home, draw, or away."
            )

        if market == "double_chance":
            if outcome == "1x":
                return home_goals >= away_goals
            if outcome == "x2":
                return away_goals >= home_goals
            if outcome == "12":
                return home_goals != away_goals

            raise JointOutcomeProbabilityError(
                "Double-chance outcome must be 1X, X2, or 12."
            )

        if market == "btts":
            both_score = home_goals > 0 and away_goals > 0

            if outcome == "yes":
                return both_score
            if outcome == "no":
                return not both_score

            raise JointOutcomeProbabilityError(
                "BTTS outcome must be yes or no."
            )

        if market == "total_goals":
            line = self._validate_line(selection)

            if outcome == "over":
                return total_goals > line
            if outcome == "under":
                return total_goals < line

            raise JointOutcomeProbabilityError(
                "Total-goals outcome must be over or under."
            )

        if market == "team_total":
            team = self._validate_selection_text(
                selection, "team"
            )
            line = self._validate_line(selection)

            if team == "home":
                goals = home_goals
            elif team == "away":
                goals = away_goals
            else:
                raise JointOutcomeProbabilityError(
                    "Team-total team must be home or away."
                )

            if outcome == "over":
                return goals > line
            if outcome == "under":
                return goals < line

            raise JointOutcomeProbabilityError(
                "Team-total outcome must be over or under."
            )

        if market == "exact_score":
            expected_home, expected_away = self._parse_scoreline(
                selection.get("outcome")
            )
            return (
                home_goals == expected_home
                and away_goals == expected_away
            )

        raise JointOutcomeProbabilityError(
            f"Unsupported market: {market!r}."
        )

    def analyze(
        self,
        scoreline_probabilities: dict[str, Any],
        selections: list[dict[str, Any]],
    ) -> JointOutcomeProbabilityResult:
        scorelines = self._validate_scoreline_probabilities(
            scoreline_probabilities
        )

        if not isinstance(selections, list) or len(selections) < 2:
            raise JointOutcomeProbabilityError(
                "At least two selections are required."
            )

        validated_selections: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()

        for index, selection in enumerate(selections):
            if not isinstance(selection, dict):
                raise JointOutcomeProbabilityError(
                    f"Selection {index} must be a dictionary."
                )

            market = self._validate_selection_text(
                selection, "market"
            )
            outcome = self._validate_selection_text(
                selection, "outcome"
            )

            team = selection.get("team")
            if isinstance(team, str):
                team = team.strip().lower()

            line = selection.get("line")
            if line is not None:
                try:
                    line = float(line)
                except (TypeError, ValueError) as exc:
                    raise JointOutcomeProbabilityError(
                        f"Selection {index} line must be numeric."
                    ) from exc

            identity = (market, outcome, team, line)

            if identity in seen:
                raise JointOutcomeProbabilityError(
                    f"Duplicate selection detected at index {index}."
                )

            seen.add(identity)
            validated_selections.append(selection)

        leg_probabilities: list[float] = []

        for selection in validated_selections:
            probability = sum(
                scoreline_probability
                for home_goals, away_goals, scoreline_probability
                in scorelines.values()
                if self._selection_wins(
                    selection,
                    home_goals,
                    away_goals,
                )
            )
            leg_probabilities.append(probability)

        independent_probability = float(np.prod(leg_probabilities))

        qualifying_probability = 0.0
        qualifying_count = 0

        for home_goals, away_goals, probability in scorelines.values():
            if all(
                self._selection_wins(
                    selection,
                    home_goals,
                    away_goals,
                )
                for selection in validated_selections
            ):
                qualifying_probability += probability

                if probability > 0:
                    qualifying_count += 1

        if independent_probability > 0:
            correlation_adjustment = (
                qualifying_probability / independent_probability
            )
        elif qualifying_probability == 0:
            correlation_adjustment = 1.0
        else:
            raise JointOutcomeProbabilityError(
                "Joint probability cannot be positive when an "
                "individual selection probability is zero."
            )

        if qualifying_probability > (
            independent_probability + self.probability_tolerance
        ):
            correlation_status = "positive"
        elif qualifying_probability < (
            independent_probability - self.probability_tolerance
        ):
            correlation_status = "negative"
        else:
            correlation_status = "approximately_independent"

        return JointOutcomeProbabilityResult(
            leg_probabilities=leg_probabilities,
            joint_probability=float(qualifying_probability),
            independent_probability_estimate=independent_probability,
            correlation_adjustment=float(correlation_adjustment),
            correlation_status=correlation_status,
            scoreline_count=len(scorelines),
            probability_mass_covered=sum(
                item[2] for item in scorelines.values()
            ),
            qualifying_scoreline_count=qualifying_count,
            warnings=[],
        )
