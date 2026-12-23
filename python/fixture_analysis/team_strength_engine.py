
from __future__ import annotations

from dataclasses import dataclass
from math import atan, isfinite, pi
from typing import Any

import pandas as pd

from .attacking_strength_engine import AttackingStrengthEngine
from .defensive_vulnerability_engine import DefensiveVulnerabilityEngine
from .opponent_strength_engine import OpponentStrengthEngine
from .team_consistency_engine import TeamConsistencyEngine


class TeamStrengthError(Exception):
    """Raised when unified team strength analysis cannot be completed."""


@dataclass
class TeamStrengthResult:
    """Combined attacking, defensive, consistency and opponent-adjusted assessment."""

    team: str
    matches_analyzed: int

    attack_score: float
    defensive_resilience_score: float
    consistency_score: float
    opponent_adjusted_score: float

    average_opponent_strength: float
    opponent_adjusted_performance: float

    team_strength_score: float | None
    strength_rating: str
    sufficient_data: bool

    component_sufficiency: dict[str, bool]
    data_quality: dict[str, Any]
    analyses: dict[str, dict[str, Any]]

    def summary(self) -> dict[str, Any]:
        """Return a serializable summary of the combined assessment."""
        return {
            "team": self.team,
            "matches_analyzed": self.matches_analyzed,
            "attack_score": self.attack_score,
            "defensive_resilience_score": self.defensive_resilience_score,
            "consistency_score": self.consistency_score,
            "opponent_adjusted_score": self.opponent_adjusted_score,
            "average_opponent_strength": self.average_opponent_strength,
            "opponent_adjusted_performance": self.opponent_adjusted_performance,
            "team_strength_score": self.team_strength_score,
            "strength_rating": self.strength_rating,
            "sufficient_data": self.sufficient_data,
            "component_sufficiency": dict(self.component_sufficiency),
            "data_quality": dict(self.data_quality),
            "analyses": dict(self.analyses),
        }


class TeamStrengthEngine:
    """
    Combines four existing analysis engines into one team-strength assessment.

    Score components:
        Attack:                  30%
        Defensive resilience:   30%
        Consistency:             20%
        Opponent-adjusted form:  20%

    All component scores are normalized to [0, 1].

    A final team_strength_score is only published when all four component
    engines report sufficient_data=True.
    """

    ATTACK_WEIGHT = 0.30
    DEFENSE_WEIGHT = 0.30
    CONSISTENCY_WEIGHT = 0.20
    OPPONENT_WEIGHT = 0.20

    def __init__(
        self,
        max_matches: int = 10,
        minimum_matches: int = 5,
        recency_decay: float = 0.90,
    ) -> None:
        if (
            isinstance(max_matches, bool)
            or not isinstance(max_matches, int)
            or max_matches <= 0
        ):
            raise TeamStrengthError("max_matches must be a positive integer.")

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches <= 0
        ):
            raise TeamStrengthError("minimum_matches must be a positive integer.")

        if minimum_matches > max_matches:
            raise TeamStrengthError(
                "minimum_matches cannot exceed max_matches."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not isfinite(float(recency_decay))
            or not 0 < recency_decay <= 1
        ):
            raise TeamStrengthError(
                "recency_decay must be a finite number in the interval (0, 1]."
            )

        self.max_matches = max_matches
        self.minimum_matches = minimum_matches
        self.recency_decay = float(recency_decay)

        # The component engines use a minimum of at least three matches
        # where possible. The unified engine applies its own final threshold.
        component_minimum = min(minimum_matches, max_matches)

        try:
            self.attacking_engine = AttackingStrengthEngine(
                max_matches=max_matches,
                minimum_matches=component_minimum,
                recency_decay=self.recency_decay,
            )
            self.defensive_engine = DefensiveVulnerabilityEngine(
                max_matches=max_matches,
                minimum_matches=component_minimum,
                recency_decay=self.recency_decay,
            )
            self.consistency_engine = TeamConsistencyEngine(
                max_matches=max_matches,
                minimum_matches=component_minimum,
                recency_decay=self.recency_decay,
            )
            self.opponent_engine = OpponentStrengthEngine(
                max_matches=max_matches,
                minimum_matches=component_minimum,
                recency_decay=self.recency_decay,
            )
        except Exception as exc:
            raise TeamStrengthError(
                f"Could not initialize component engines: {exc}"
            ) from exc

    @staticmethod
    def _validate_team(team: str) -> str:
        if not isinstance(team, str) or not team.strip():
            raise TeamStrengthError("team must be a non-empty string.")
        return team.strip()

    @staticmethod
    def _validate_matches(matches: pd.DataFrame) -> None:
        if not isinstance(matches, pd.DataFrame):
            raise TeamStrengthError("matches must be a pandas DataFrame.")

        required_columns = {
            "HomeTeam",
            "AwayTeam",
            "FTHG",
            "FTAG",
        }

        missing = required_columns.difference(matches.columns)

        if missing:
            raise TeamStrengthError(
                f"matches is missing required columns: {sorted(missing)}"
            )

    @staticmethod
    def _validate_unit_score(value: Any, field_name: str) -> float:
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise TeamStrengthError(
                f"{field_name} must be a numeric score between 0 and 1."
            ) from exc

        if not isfinite(score) or not 0 <= score <= 1:
            raise TeamStrengthError(
                f"{field_name} must be a finite score between 0 and 1."
            )

        return score

    @staticmethod
    def _opponent_performance_score(value: Any) -> float:
        """
        Convert opponent-adjusted performance to a bounded 0-1 score.

        atan preserves the ordering of positive and negative performance
        values while preventing unusually large values from dominating.
        Zero performance maps to 0.5.
        """
        try:
            performance = float(value)
        except (TypeError, ValueError) as exc:
            raise TeamStrengthError(
                "opponent_adjusted_performance must be numeric."
            ) from exc

        if not isfinite(performance):
            raise TeamStrengthError(
                "opponent_adjusted_performance must be finite."
            )

        return 0.5 + atan(performance) / pi

    @staticmethod
    def _rating(score: float | None, sufficient_data: bool) -> str:
        if not sufficient_data or score is None:
            return "INSUFFICIENT_DATA"

        if score >= 0.80:
            return "VERY_STRONG"
        if score >= 0.65:
            return "STRONG"
        if score >= 0.50:
            return "BALANCED"
        if score >= 0.35:
            return "WEAK"
        return "VERY_WEAK"

    @staticmethod
    def _summary(result: Any, component_name: str) -> dict[str, Any]:
        if not hasattr(result, "summary") or not callable(result.summary):
            raise TeamStrengthError(
                f"{component_name} result does not provide a summary() method."
            )

        summary = result.summary()

        if not isinstance(summary, dict):
            raise TeamStrengthError(
                f"{component_name} summary() must return a dictionary."
            )

        return summary

    def analyze(
        self,
        matches: pd.DataFrame,
        team: str,
    ) -> TeamStrengthResult:
        """
        Analyze one team's overall strength using historical match data.

        Expected columns:
            HomeTeam, AwayTeam, FTHG, FTAG

        Date is also expected by the underlying opponent-strength analysis.
        """
        team = self._validate_team(team)
        self._validate_matches(matches)

        if matches.empty:
            raise TeamStrengthError(
                "Cannot calculate team strength from an empty DataFrame."
            )

        try:
            attack = self.attacking_engine.analyze(matches, team)
            defense = self.defensive_engine.analyze(matches, team)
            consistency = self.consistency_engine.analyze(matches, team)
            opponent = self.opponent_engine.analyze(matches, team)
        except Exception as exc:
            raise TeamStrengthError(
                f"Component analysis failed for {team}: {exc}"
            ) from exc

        try:
            attack_score = self._validate_unit_score(
                attack.attack_strength_score,
                "attack_strength_score",
            )

            vulnerability = self._validate_unit_score(
                defense.defensive_vulnerability_score,
                "defensive_vulnerability_score",
            )
            defensive_resilience = 1.0 - vulnerability

            consistency_score = self._validate_unit_score(
                consistency.consistency_score,
                "consistency_score",
            )

            opponent_adjusted_performance = float(
                opponent.opponent_adjusted_performance
            )
            opponent_score = self._opponent_performance_score(
                opponent_adjusted_performance
            )

            average_opponent_strength = float(
                opponent.average_opponent_strength
            )

            if not isfinite(average_opponent_strength):
                raise TeamStrengthError(
                    "average_opponent_strength must be finite."
                )

            component_sufficiency = {
                "attacking_strength": bool(attack.sufficient_data),
                "defensive_vulnerability": bool(defense.sufficient_data),
                "team_consistency": bool(consistency.sufficient_data),
                "opponent_strength": bool(opponent.sufficient_data),
            }

            sufficient_data = (
                all(component_sufficiency.values())
                and min(
                    int(attack.matches_analyzed),
                    int(defense.total_matches),
                    int(consistency.total_matches),
                    int(opponent.matches_analyzed),
                ) >= self.minimum_matches
            )

            if sufficient_data:
                team_strength_score = (
                    attack_score * self.ATTACK_WEIGHT
                    + defensive_resilience * self.DEFENSE_WEIGHT
                    + consistency_score * self.CONSISTENCY_WEIGHT
                    + opponent_score * self.OPPONENT_WEIGHT
                )
                team_strength_score = round(team_strength_score, 6)
            else:
                team_strength_score = None

            strength_rating = self._rating(
                team_strength_score,
                sufficient_data,
            )

            matches_analyzed = min(
                int(attack.matches_analyzed),
                int(defense.total_matches),
                int(consistency.total_matches),
                int(opponent.matches_analyzed),
            )

            analyses = {
                "attacking_strength": self._summary(
                    attack, "attacking_strength"
                ),
                "defensive_vulnerability": self._summary(
                    defense, "defensive_vulnerability"
                ),
                "team_consistency": self._summary(
                    consistency, "team_consistency"
                ),
                "opponent_strength": self._summary(
                    opponent, "opponent_strength"
                ),
            }

        except TeamStrengthError:
            raise
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise TeamStrengthError(
                f"Could not combine component results for {team}: {exc}"
            ) from exc

        data_quality = {
            "team": team,
            "matches_analyzed": matches_analyzed,
            "minimum_matches_required": self.minimum_matches,
            "component_sufficiency": dict(component_sufficiency),
            "all_components_sufficient": all(
                component_sufficiency.values()
            ),
            "sufficient_data": sufficient_data,
            "final_score_available": team_strength_score is not None,
            "component_count": len(component_sufficiency),
            "successful_component_count": sum(
                component_sufficiency.values()
            ),
        }

        return TeamStrengthResult(
            team=team,
            matches_analyzed=matches_analyzed,
            attack_score=round(attack_score, 6),
            defensive_resilience_score=round(
                defensive_resilience, 6
            ),
            consistency_score=round(consistency_score, 6),
            opponent_adjusted_score=round(opponent_score, 6),
            average_opponent_strength=average_opponent_strength,
            opponent_adjusted_performance=opponent_adjusted_performance,
            team_strength_score=team_strength_score,
            strength_rating=strength_rating,
            sufficient_data=sufficient_data,
            component_sufficiency=component_sufficiency,
            data_quality=data_quality,
            analyses=analyses,
        )
