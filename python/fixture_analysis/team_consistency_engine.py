
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class TeamConsistencyError(Exception):
    """Raised when team consistency analysis cannot be completed."""


@dataclass
class TeamConsistencyResult:
    """Contains a team's consistency statistics."""

    team: str
    total_matches: int

    wins: int
    draws: int
    losses: int

    total_points: int
    points_per_game: float

    total_goals_scored: int
    total_goals_conceded: int
    average_goals_scored: float
    average_goals_conceded: float

    win_rate: float
    draw_rate: float
    loss_rate: float

    goals_scored_std: float
    goals_conceded_std: float
    goal_difference_std: float

    clean_sheets: int
    clean_sheet_rate: float
    failed_to_score: int
    failed_to_score_rate: float

    home_matches: int
    away_matches: int

    home_wins: int
    home_draws: int
    home_losses: int

    away_wins: int
    away_draws: int
    away_losses: int

    home_points_per_game: float
    away_points_per_game: float

    recency_weighted_points_per_game: float
    recency_weighted_goals_scored: float
    recency_weighted_goals_conceded: float

    goals_scored_cv: float
    goals_conceded_cv: float

    consistency_score: float
    sufficient_data: bool

    data_quality: dict[str, Any]
    matches: pd.DataFrame

    def summary(self) -> dict[str, Any]:
        """Return a serializable summary of the analysis."""

        return {
            "team": self.team,
            "total_matches": self.total_matches,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "total_points": self.total_points,
            "points_per_game": self.points_per_game,
            "total_goals_scored": self.total_goals_scored,
            "total_goals_conceded": self.total_goals_conceded,
            "average_goals_scored": self.average_goals_scored,
            "average_goals_conceded": self.average_goals_conceded,
            "win_rate": self.win_rate,
            "draw_rate": self.draw_rate,
            "loss_rate": self.loss_rate,
            "goals_scored_std": self.goals_scored_std,
            "goals_conceded_std": self.goals_conceded_std,
            "goal_difference_std": self.goal_difference_std,
            "clean_sheets": self.clean_sheets,
            "clean_sheet_rate": self.clean_sheet_rate,
            "failed_to_score": self.failed_to_score,
            "failed_to_score_rate": self.failed_to_score_rate,
            "home_matches": self.home_matches,
            "away_matches": self.away_matches,
            "home_points_per_game": self.home_points_per_game,
            "away_points_per_game": self.away_points_per_game,
            "recency_weighted_points_per_game": (
                self.recency_weighted_points_per_game
            ),
            "recency_weighted_goals_scored": (
                self.recency_weighted_goals_scored
            ),
            "recency_weighted_goals_conceded": (
                self.recency_weighted_goals_conceded
            ),
            "goals_scored_cv": self.goals_scored_cv,
            "goals_conceded_cv": self.goals_conceded_cv,
            "consistency_score": self.consistency_score,
            "sufficient_data": self.sufficient_data,
            "data_quality": self.data_quality,
        }


class TeamConsistencyEngine:
    """Measures the consistency of a team's historical performances."""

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
            raise TeamConsistencyError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches <= 0
        ):
            raise TeamConsistencyError(
                "minimum_matches must be a positive integer."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not np.isfinite(recency_decay)
            or not 0 < recency_decay <= 1
        ):
            raise TeamConsistencyError(
                "recency_decay must be greater than 0 and at most 1."
            )

        self.max_matches = max_matches
        self.minimum_matches = minimum_matches
        self.recency_decay = float(recency_decay)

    @staticmethod
    def _team_key(value: Any) -> str:
        """Normalize team names for reliable matching."""

        if pd.isna(value):
            return ""

        return "".join(str(value).split()).casefold()

    @staticmethod
    def _safe_rate(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else 0.0

    @staticmethod
    def _weighted_average(
        values: np.ndarray,
        decay: float,
    ) -> float:
        """Calculate a weighted average, newest match first."""

        if len(values) == 0:
            return 0.0

        weights = decay ** np.arange(len(values))
        return float(np.average(values, weights=weights))

    @staticmethod
    def _coefficient_of_variation(
        values: np.ndarray,
    ) -> float:
        mean_value = float(np.mean(values))

        if abs(mean_value) < 1e-12:
            return 0.0

        return float(np.std(values, ddof=0) / abs(mean_value))

    def analyze(
        self,
        matches: pd.DataFrame,
        team: str,
    ) -> TeamConsistencyResult:
        """Analyze a team's consistency from historical full-time results."""

        if not isinstance(matches, pd.DataFrame):
            raise TeamConsistencyError(
                "matches must be a pandas DataFrame."
            )

        if matches.empty:
            raise TeamConsistencyError("matches DataFrame is empty.")

        if not isinstance(team, str) or not team.strip():
            raise TeamConsistencyError("A valid team name is required.")

        missing = self.REQUIRED_COLUMNS.difference(matches.columns)

        if missing:
            raise TeamConsistencyError(
                f"Missing required columns: {sorted(missing)}"
            )

        data = matches.copy()

        if data[list(self.REQUIRED_COLUMNS)].isna().any().any():
            raise TeamConsistencyError(
                "Required match fields cannot contain missing values."
            )

        try:
            data["Date"] = pd.to_datetime(
                data["Date"],
                errors="raise",
                utc=True,
            )
        except (ValueError, TypeError, OverflowError) as exc:
            raise TeamConsistencyError(
                "Match dates contain invalid values."
            ) from exc

        for column in ("FTHG", "FTAG"):
            try:
                numeric = pd.to_numeric(data[column], errors="raise")
            except (ValueError, TypeError) as exc:
                raise TeamConsistencyError(
                    f"{column} must contain numeric scores."
                ) from exc

            if not np.isfinite(numeric.to_numpy(dtype=float)).all():
                raise TeamConsistencyError(
                    f"{column} contains non-finite scores."
                )

            if (numeric < 0).any() or not np.equal(
                numeric.to_numpy(dtype=float),
                np.floor(numeric.to_numpy(dtype=float)),
            ).all():
                raise TeamConsistencyError(
                    f"{column} must contain non-negative whole numbers."
                )

            data[column] = numeric.astype(int)

        data["_home_key"] = data["HomeTeam"].map(self._team_key)
        data["_away_key"] = data["AwayTeam"].map(self._team_key)

        target = self._team_key(team)

        if not target:
            raise TeamConsistencyError("A valid team name is required.")

        if (
            (data["_home_key"] == "").any()
            or (data["_away_key"] == "").any()
        ):
            raise TeamConsistencyError(
                "HomeTeam and AwayTeam cannot contain empty team names."
            )

        # Remove repeated representations of the same fixture.
        data = data.drop_duplicates(
            subset=[
                "Date",
                "_home_key",
                "_away_key",
                "FTHG",
                "FTAG",
            ],
            keep="first",
        )

        team_mask = (
            (data["_home_key"] == target)
            | (data["_away_key"] == target)
        )

        team_matches = data.loc[team_mask].copy()

        if team_matches.empty:
            raise TeamConsistencyError(
                f"No historical matches found for team: {team}"
            )

        # A team cannot play itself.
        self_matches = team_matches[
            team_matches["_home_key"] == team_matches["_away_key"]
        ]

        if not self_matches.empty:
            raise TeamConsistencyError(
                "A fixture cannot contain the same team twice."
            )

        team_matches = team_matches.sort_values(
            "Date",
            ascending=False,
            kind="stable",
        ).head(self.max_matches).copy()

        is_home = team_matches["_home_key"] == target

        team_matches["TeamGoals"] = np.where(
            is_home,
            team_matches["FTHG"],
            team_matches["FTAG"],
        )

        team_matches["OpponentGoals"] = np.where(
            is_home,
            team_matches["FTAG"],
            team_matches["FTHG"],
        )

        team_matches["GoalDifference"] = (
            team_matches["TeamGoals"] - team_matches["OpponentGoals"]
        )

        team_matches["Points"] = np.select(
            [
                team_matches["GoalDifference"] > 0,
                team_matches["GoalDifference"] == 0,
            ],
            [3, 1],
            default=0,
        ).astype(int)

        team_matches["Result"] = np.select(
            [
                team_matches["GoalDifference"] > 0,
                team_matches["GoalDifference"] == 0,
            ],
            ["W", "D"],
            default="L",
        )

        team_matches["IsHome"] = is_home.to_numpy()

        count = len(team_matches)

        wins = int((team_matches["Result"] == "W").sum())
        draws = int((team_matches["Result"] == "D").sum())
        losses = int((team_matches["Result"] == "L").sum())

        total_points = int(team_matches["Points"].sum())

        goals_scored = team_matches["TeamGoals"].to_numpy(dtype=float)
        goals_conceded = team_matches["OpponentGoals"].to_numpy(dtype=float)
        goal_differences = team_matches[
            "GoalDifference"
        ].to_numpy(dtype=float)
        points = team_matches["Points"].to_numpy(dtype=float)

        total_scored = int(goals_scored.sum())
        total_conceded = int(goals_conceded.sum())

        scored_std = float(np.std(goals_scored, ddof=0))
        conceded_std = float(np.std(goals_conceded, ddof=0))
        difference_std = float(np.std(goal_differences, ddof=0))

        clean_sheets = int((goals_conceded == 0).sum())
        failed_to_score = int((goals_scored == 0).sum())

        home = team_matches[team_matches["IsHome"]]
        away = team_matches[~team_matches["IsHome"]]

        home_wins = int((home["Result"] == "W").sum())
        home_draws = int((home["Result"] == "D").sum())
        home_losses = int((home["Result"] == "L").sum())

        away_wins = int((away["Result"] == "W").sum())
        away_draws = int((away["Result"] == "D").sum())
        away_losses = int((away["Result"] == "L").sum())

        home_points = int(home["Points"].sum())
        away_points = int(away["Points"].sum())

        weighted_points = self._weighted_average(
            points,
            self.recency_decay,
        )

        weighted_scored = self._weighted_average(
            goals_scored,
            self.recency_decay,
        )

        weighted_conceded = self._weighted_average(
            goals_conceded,
            self.recency_decay,
        )

        scored_cv = self._coefficient_of_variation(goals_scored)
        conceded_cv = self._coefficient_of_variation(goals_conceded)

        # Lower performance variability contributes to a higher score.
        # The score is deliberately bounded between zero and one.
        average_variability = (
            scored_cv + conceded_cv
        ) / 2

        consistency_score = float(
            1 / (1 + average_variability)
        )

        quality = {
            "input_rows": int(len(matches)),
            "unique_rows": int(len(data)),
            "duplicate_rows_removed": int(len(matches) - len(data)),
            "team_matches_found": int(count),
            "matches_analyzed": int(count),
            "invalid_rows": 0,
            "sufficient_data": bool(
                count >= self.minimum_matches
            ),
        }

        output_matches = team_matches.drop(
            columns=["_home_key", "_away_key"],
            errors="ignore",
        ).reset_index(drop=True)

        return TeamConsistencyResult(
            team=team.strip(),
            total_matches=count,
            wins=wins,
            draws=draws,
            losses=losses,
            total_points=total_points,
            points_per_game=float(total_points / count),
            total_goals_scored=total_scored,
            total_goals_conceded=total_conceded,
            average_goals_scored=float(total_scored / count),
            average_goals_conceded=float(total_conceded / count),
            win_rate=self._safe_rate(wins, count),
            draw_rate=self._safe_rate(draws, count),
            loss_rate=self._safe_rate(losses, count),
            goals_scored_std=scored_std,
            goals_conceded_std=conceded_std,
            goal_difference_std=difference_std,
            clean_sheets=clean_sheets,
            clean_sheet_rate=self._safe_rate(clean_sheets, count),
            failed_to_score=failed_to_score,
            failed_to_score_rate=self._safe_rate(
                failed_to_score,
                count,
            ),
            home_matches=len(home),
            away_matches=len(away),
            home_wins=home_wins,
            home_draws=home_draws,
            home_losses=home_losses,
            away_wins=away_wins,
            away_draws=away_draws,
            away_losses=away_losses,
            home_points_per_game=self._safe_rate(
                home_points,
                len(home),
            ),
            away_points_per_game=self._safe_rate(
                away_points,
                len(away),
            ),
            recency_weighted_points_per_game=weighted_points,
            recency_weighted_goals_scored=weighted_scored,
            recency_weighted_goals_conceded=weighted_conceded,
            goals_scored_cv=scored_cv,
            goals_conceded_cv=conceded_cv,
            consistency_score=consistency_score,
            sufficient_data=count >= self.minimum_matches,
            data_quality=quality,
            matches=output_matches,
        )
