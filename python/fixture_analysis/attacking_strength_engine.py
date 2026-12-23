
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class AttackingStrengthError(Exception):
    """Raised when attacking strength analysis cannot be completed."""


@dataclass
class AttackingStrengthResult:
    team: str
    matches_analyzed: int
    total_goals_scored: int
    avg_goals_scored: float
    goals_scored_std: float
    scored_1plus_rate: float
    scored_2plus_rate: float
    scored_3plus_rate: float
    failed_to_score: int
    failed_to_score_rate: float
    home_matches: int
    away_matches: int
    home_goals_scored: int
    away_goals_scored: int
    home_avg_goals_scored: float
    away_avg_goals_scored: float
    multi_goal_matches: int
    scoring_consistency: float
    attack_strength_score: float
    recency_weighted_avg_goals: float
    sufficient_data: bool
    data_quality: dict[str, Any]
    matches: pd.DataFrame

    def summary(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "matches_analyzed": self.matches_analyzed,
            "total_goals_scored": self.total_goals_scored,
            "avg_goals_scored": self.avg_goals_scored,
            "goals_scored_std": self.goals_scored_std,
            "scored_1plus_rate": self.scored_1plus_rate,
            "scored_2plus_rate": self.scored_2plus_rate,
            "scored_3plus_rate": self.scored_3plus_rate,
            "failed_to_score": self.failed_to_score,
            "failed_to_score_rate": self.failed_to_score_rate,
            "home_matches": self.home_matches,
            "away_matches": self.away_matches,
            "home_goals_scored": self.home_goals_scored,
            "away_goals_scored": self.away_goals_scored,
            "home_avg_goals_scored": self.home_avg_goals_scored,
            "away_avg_goals_scored": self.away_avg_goals_scored,
            "multi_goal_matches": self.multi_goal_matches,
            "scoring_consistency": self.scoring_consistency,
            "attack_strength_score": self.attack_strength_score,
            "recency_weighted_avg_goals": self.recency_weighted_avg_goals,
            "sufficient_data": self.sufficient_data,
            "data_quality": self.data_quality,
        }


class AttackingStrengthEngine:
    """Analyzes a team's attacking output from historical fixtures."""

    REQUIRED_COLUMNS = {
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
    }

    def __init__(
        self,
        max_matches: int = 10,
        minimum_matches: int = 3,
        recency_decay: float = 0.90,
    ) -> None:
        if (
            isinstance(max_matches, bool)
            or not isinstance(max_matches, int)
            or max_matches <= 0
        ):
            raise AttackingStrengthError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches <= 0
        ):
            raise AttackingStrengthError(
                "minimum_matches must be a positive integer."
            )

        if minimum_matches > max_matches:
            raise AttackingStrengthError(
                "minimum_matches cannot exceed max_matches."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not np.isfinite(recency_decay)
            or not 0 < recency_decay <= 1
        ):
            raise AttackingStrengthError(
                "recency_decay must be greater than 0 and at most 1."
            )

        self.max_matches = max_matches
        self.minimum_matches = minimum_matches
        self.recency_decay = float(recency_decay)

    @staticmethod
    def _team_key(value: Any) -> str:
        if pd.isna(value):
            return ""
        return "".join(str(value).split()).casefold()

    @staticmethod
    def _safe_rate(numerator: int, denominator: int) -> float:
        if denominator == 0:
            return 0.0
        return float(numerator / denominator)

    def analyze(
        self,
        matches: pd.DataFrame,
        team: str,
    ) -> AttackingStrengthResult:
        if not isinstance(matches, pd.DataFrame) or matches.empty:
            raise AttackingStrengthError(
                "matches must be a non-empty pandas DataFrame."
            )

        if not isinstance(team, str) or not team.strip():
            raise AttackingStrengthError(
                "team must be a non-empty string."
            )

        missing = self.REQUIRED_COLUMNS.difference(matches.columns)
        if missing:
            raise AttackingStrengthError(
                f"Missing required columns: {sorted(missing)}"
            )

        data = matches.copy()

        data["_date"] = pd.to_datetime(
            data["Date"],
            errors="coerce",
            utc=True,
        )

        if data["_date"].isna().any():
            raise AttackingStrengthError(
                "Invalid or missing match dates detected."
            )

        for column in ("FTHG", "FTAG"):
            values = pd.to_numeric(data[column], errors="coerce")

            if values.isna().any():
                raise AttackingStrengthError(
                    f"{column} contains missing or non-numeric scores."
                )

            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise AttackingStrengthError(
                    f"{column} contains non-finite scores."
                )

            if (values < 0).any():
                raise AttackingStrengthError(
                    f"{column} cannot contain negative scores."
                )

            if (values % 1 != 0).any():
                raise AttackingStrengthError(
                    f"{column} must contain whole-number scores."
                )

            data[column] = values.astype(int)

        if data["HomeTeam"].isna().any() or data["AwayTeam"].isna().any():
            raise AttackingStrengthError(
                "HomeTeam and AwayTeam cannot contain missing values."
            )

        data["_home_key"] = data["HomeTeam"].map(self._team_key)
        data["_away_key"] = data["AwayTeam"].map(self._team_key)

        team_key = self._team_key(team)

        team_matches = data.loc[
            (data["_home_key"] == team_key)
            | (data["_away_key"] == team_key)
        ].copy()

        if team_matches.empty:
            raise AttackingStrengthError(
                f"No historical matches found for team: {team}"
            )

        team_matches = team_matches.sort_values(
            "_date",
            ascending=False,
            kind="stable",
        )

        # Remove duplicate fixtures using date and normalized team identities.
        team_matches["_fixture_key"] = team_matches.apply(
            lambda row: (
                row["_date"],
                row["_home_key"],
                row["_away_key"],
            ),
            axis=1,
        )

        team_matches = team_matches.drop_duplicates(
            subset=["_fixture_key"],
            keep="first",
        )

        team_matches = team_matches.head(self.max_matches).copy()

        team_matches["_is_home"] = (
            team_matches["_home_key"] == team_key
        )

        team_matches["_goals_scored"] = np.where(
            team_matches["_is_home"],
            team_matches["FTHG"],
            team_matches["FTAG"],
        )

        team_matches = team_matches.reset_index(drop=True)

        goals = team_matches["_goals_scored"].astype(int)
        count = len(team_matches)

        total_goals = int(goals.sum())
        average_goals = float(goals.mean())
        goals_std = float(goals.std(ddof=0))

        scored_1plus = int((goals >= 1).sum())
        scored_2plus = int((goals >= 2).sum())
        scored_3plus = int((goals >= 3).sum())

        failed_to_score = int((goals == 0).sum())
        multi_goal_matches = int((goals >= 2).sum())

        home_data = team_matches.loc[team_matches["_is_home"]]
        away_data = team_matches.loc[~team_matches["_is_home"]]

        home_matches = len(home_data)
        away_matches = len(away_data)

        home_goals = int(home_data["_goals_scored"].sum())
        away_goals = int(away_data["_goals_scored"].sum())

        home_average = (
            float(home_data["_goals_scored"].mean())
            if home_matches
            else 0.0
        )

        away_average = (
            float(away_data["_goals_scored"].mean())
            if away_matches
            else 0.0
        )

        # Newest match receives the largest weight.
        weights = np.array(
            [
                self.recency_decay ** index
                for index in range(count)
            ],
            dtype=float,
        )

        recency_average = float(
            np.average(goals.to_numpy(dtype=float), weights=weights)
        )

        # Consistency rewards reliable scoring and penalizes high variation.
        if average_goals == 0:
            scoring_consistency = 0.0
        else:
            coefficient_variation = goals_std / average_goals
            scoring_consistency = float(
                1.0 / (1.0 + coefficient_variation)
            )

        # Bounded attacking score. These are descriptive indicators,
        # not calibrated match-winning probabilities.
        attack_strength_score = float(
            0.40 * min(average_goals / 3.0, 1.0)
            + 0.25 * self._safe_rate(scored_1plus, count)
            + 0.20 * self._safe_rate(scored_2plus, count)
            + 0.15 * min(recency_average / 3.0, 1.0)
        )

        attack_strength_score = float(
            np.clip(attack_strength_score, 0.0, 1.0)
        )

        sufficient_data = count >= self.minimum_matches

        quality = {
            "matches_analyzed": count,
            "minimum_matches_required": self.minimum_matches,
            "sufficient_data": sufficient_data,
            "has_home_matches": home_matches > 0,
            "has_away_matches": away_matches > 0,
            "date_sorted": True,
            "duplicates_removed": True,
            "score_data_valid": True,
        }

        output_matches = team_matches.drop(
            columns=[
                "_home_key",
                "_away_key",
                "_fixture_key",
            ]
        ).copy()

        output_matches = output_matches.rename(
            columns={
                "_date": "ParsedDate",
                "_is_home": "IsHome",
                "_goals_scored": "GoalsScored",
            }
        )

        return AttackingStrengthResult(
            team=team.strip(),
            matches_analyzed=count,
            total_goals_scored=total_goals,
            avg_goals_scored=average_goals,
            goals_scored_std=goals_std,
            scored_1plus_rate=self._safe_rate(scored_1plus, count),
            scored_2plus_rate=self._safe_rate(scored_2plus, count),
            scored_3plus_rate=self._safe_rate(scored_3plus, count),
            failed_to_score=failed_to_score,
            failed_to_score_rate=self._safe_rate(
                failed_to_score,
                count,
            ),
            home_matches=home_matches,
            away_matches=away_matches,
            home_goals_scored=home_goals,
            away_goals_scored=away_goals,
            home_avg_goals_scored=home_average,
            away_avg_goals_scored=away_average,
            multi_goal_matches=multi_goal_matches,
            scoring_consistency=scoring_consistency,
            attack_strength_score=attack_strength_score,
            recency_weighted_avg_goals=recency_average,
            sufficient_data=sufficient_data,
            data_quality=quality,
            matches=output_matches,
        )
