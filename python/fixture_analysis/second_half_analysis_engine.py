
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class SecondHalfAnalysisError(Exception):
    """Raised when second-half analysis cannot be completed."""


@dataclass
class SecondHalfAnalysisResult:
    team: str
    matches_analyzed: int

    second_half_goals_scored: int
    second_half_goals_conceded: int
    total_second_half_goals: int

    avg_second_half_goals_scored: float
    avg_second_half_goals_conceded: float
    avg_second_half_total_goals: float

    over_0_5_rate: float
    over_1_5_rate: float
    over_2_5_rate: float

    under_0_5_rate: float
    under_1_5_rate: float

    second_half_btts_rate: float
    second_half_clean_sheets: int
    second_half_failed_to_score: int

    home_matches: int
    away_matches: int

    home_avg_second_half_goals_scored: float
    away_avg_second_half_goals_scored: float

    home_avg_second_half_goals_conceded: float
    away_avg_second_half_goals_conceded: float

    leading_after_second_half: int
    drawing_after_second_half: int
    trailing_after_second_half: int

    recency_weighted_goals_scored: float
    recency_weighted_goals_conceded: float

    sufficient_data: bool
    data_quality: dict[str, Any]
    matches: pd.DataFrame

    def summary(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "matches_analyzed": self.matches_analyzed,
            "second_half_goals_scored": self.second_half_goals_scored,
            "second_half_goals_conceded": self.second_half_goals_conceded,
            "total_second_half_goals": self.total_second_half_goals,
            "avg_second_half_goals_scored":
                self.avg_second_half_goals_scored,
            "avg_second_half_goals_conceded":
                self.avg_second_half_goals_conceded,
            "avg_second_half_total_goals":
                self.avg_second_half_total_goals,
            "over_0_5_rate": self.over_0_5_rate,
            "over_1_5_rate": self.over_1_5_rate,
            "over_2_5_rate": self.over_2_5_rate,
            "under_0_5_rate": self.under_0_5_rate,
            "under_1_5_rate": self.under_1_5_rate,
            "second_half_btts_rate": self.second_half_btts_rate,
            "second_half_clean_sheets": self.second_half_clean_sheets,
            "second_half_failed_to_score":
                self.second_half_failed_to_score,
            "home_matches": self.home_matches,
            "away_matches": self.away_matches,
            "home_avg_second_half_goals_scored":
                self.home_avg_second_half_goals_scored,
            "away_avg_second_half_goals_scored":
                self.away_avg_second_half_goals_scored,
            "home_avg_second_half_goals_conceded":
                self.home_avg_second_half_goals_conceded,
            "away_avg_second_half_goals_conceded":
                self.away_avg_second_half_goals_conceded,
            "leading_after_second_half":
                self.leading_after_second_half,
            "drawing_after_second_half":
                self.drawing_after_second_half,
            "trailing_after_second_half":
                self.trailing_after_second_half,
            "recency_weighted_goals_scored":
                self.recency_weighted_goals_scored,
            "recency_weighted_goals_conceded":
                self.recency_weighted_goals_conceded,
            "sufficient_data": self.sufficient_data,
            "data_quality": self.data_quality,
        }


class SecondHalfAnalysisEngine:
    """Analyzes a team's second-half performance from match results."""

    REQUIRED_COLUMNS = {
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "HTHG",
        "HTAG",
    }

    SCORE_COLUMNS = ["FTHG", "FTAG", "HTHG", "HTAG"]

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
            raise SecondHalfAnalysisError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches <= 0
        ):
            raise SecondHalfAnalysisError(
                "minimum_matches must be a positive integer."
            )

        if minimum_matches > max_matches:
            raise SecondHalfAnalysisError(
                "minimum_matches cannot exceed max_matches."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not 0 < recency_decay <= 1
        ):
            raise SecondHalfAnalysisError(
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
    def _safe_average(values: pd.Series) -> float:
        if len(values) == 0:
            return 0.0
        return float(values.mean())

    def analyze(
        self,
        data: pd.DataFrame,
        team: str,
    ) -> SecondHalfAnalysisResult:
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise SecondHalfAnalysisError(
                "Input data must be a non-empty DataFrame."
            )

        if not isinstance(team, str) or not team.strip():
            raise SecondHalfAnalysisError(
                "A valid team name must be provided."
            )

        missing = self.REQUIRED_COLUMNS.difference(data.columns)
        if missing:
            raise SecondHalfAnalysisError(
                f"Missing required columns: {sorted(missing)}"
            )

        df = data.copy()

        df["_home_key"] = df["HomeTeam"].apply(self._team_key)
        df["_away_key"] = df["AwayTeam"].apply(self._team_key)

        team_key = self._team_key(team)

        df = df[
            (df["_home_key"] == team_key)
            | (df["_away_key"] == team_key)
        ].copy()

        if df.empty:
            raise SecondHalfAnalysisError(
                f"No matches found for team: {team}"
            )

        # Parse dates consistently as UTC.
        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce",
            utc=True,
        )

        if df["Date"].isna().any():
            raise SecondHalfAnalysisError(
                "Relevant matches contain invalid dates."
            )

        # Validate full-time and half-time scores.
        for column in self.SCORE_COLUMNS:
            numeric = pd.to_numeric(df[column], errors="coerce")

            if numeric.isna().any():
                raise SecondHalfAnalysisError(
                    f"Invalid score values in {column}."
                )

            if not np.isfinite(numeric.to_numpy(dtype=float)).all():
                raise SecondHalfAnalysisError(
                    f"Non-finite score values in {column}."
                )

            if (numeric < 0).any():
                raise SecondHalfAnalysisError(
                    f"Negative score values in {column}."
                )

            if (numeric % 1 != 0).any():
                raise SecondHalfAnalysisError(
                    f"Score values in {column} must be integers."
                )

            df[column] = numeric.astype(int)

        if (
            (df["FTHG"] < df["HTHG"]).any()
            or (df["FTAG"] < df["HTAG"]).any()
        ):
            raise SecondHalfAnalysisError(
                "Full-time scores cannot be lower than half-time scores."
            )

        # Remove repeated fixtures.
        duplicate_columns = [
            "Date",
            "_home_key",
            "_away_key",
        ]

        before_deduplication = len(df)
        df = df.drop_duplicates(
            subset=duplicate_columns,
            keep="first",
        ).copy()

        duplicates_removed = before_deduplication - len(df)

        # Most recent matches first.
        df = df.sort_values(
            "Date",
            ascending=False,
            kind="stable",
        ).head(self.max_matches).copy()

        if df.empty:
            raise SecondHalfAnalysisError(
                "No valid matches remain after processing."
            )

        is_home = df["_home_key"] == team_key

        # Calculate second-half scores for both teams.
        df["SecondHalfHomeGoals"] = df["FTHG"] - df["HTHG"]
        df["SecondHalfAwayGoals"] = df["FTAG"] - df["HTAG"]

        df["TeamSecondHalfGoalsScored"] = np.where(
            is_home,
            df["SecondHalfHomeGoals"],
            df["SecondHalfAwayGoals"],
        )

        df["TeamSecondHalfGoalsConceded"] = np.where(
            is_home,
            df["SecondHalfAwayGoals"],
            df["SecondHalfHomeGoals"],
        )

        df["SecondHalfTotalGoals"] = (
            df["SecondHalfHomeGoals"]
            + df["SecondHalfAwayGoals"]
        )

        df["SecondHalfBTTS"] = (
            (df["SecondHalfHomeGoals"] > 0)
            & (df["SecondHalfAwayGoals"] > 0)
        )

        # Full-time result: position after the second half.
        df["TeamFullTimeGoals"] = np.where(
            is_home,
            df["FTHG"],
            df["FTAG"],
        )

        df["OpponentFullTimeGoals"] = np.where(
            is_home,
            df["FTAG"],
            df["FTHG"],
        )

        df["SecondHalfResult"] = np.select(
            [
                df["TeamFullTimeGoals"] > df["OpponentFullTimeGoals"],
                df["TeamFullTimeGoals"] == df["OpponentFullTimeGoals"],
            ],
            ["W", "D"],
            default="L",
        )

        scored = df["TeamSecondHalfGoalsScored"]
        conceded = df["TeamSecondHalfGoalsConceded"]
        totals = df["SecondHalfTotalGoals"]

        count = len(df)

        home_data = df[is_home]
        away_data = df[~is_home]

        home_scored = home_data["TeamSecondHalfGoalsScored"]
        away_scored = away_data["TeamSecondHalfGoalsScored"]

        home_conceded = home_data["TeamSecondHalfGoalsConceded"]
        away_conceded = away_data["TeamSecondHalfGoalsConceded"]

        # Newest match gets the highest weight.
        weights = np.array(
            [
                self.recency_decay ** index
                for index in range(count)
            ],
            dtype=float,
        )
        weights /= weights.sum()

        weighted_scored = float(
            np.average(scored.to_numpy(dtype=float), weights=weights)
        )
        weighted_conceded = float(
            np.average(conceded.to_numpy(dtype=float), weights=weights)
        )

        sufficient_data = count >= self.minimum_matches

        data_quality = {
            "matches_available": before_deduplication,
            "matches_analyzed": count,
            "duplicates_removed": duplicates_removed,
            "invalid_matches": 0,
            "sufficient_data": sufficient_data,
            "minimum_matches_required": self.minimum_matches,
            "max_matches_configured": self.max_matches,
            "date_valid": True,
            "scores_valid": True,
            "second_half_scores_valid": True,
        }

        # Remove internal normalization columns from returned match data.
        output_matches = df.drop(
            columns=["_home_key", "_away_key"],
        ).reset_index(drop=True)

        return SecondHalfAnalysisResult(
            team=team.strip(),
            matches_analyzed=count,

            second_half_goals_scored=int(scored.sum()),
            second_half_goals_conceded=int(conceded.sum()),
            total_second_half_goals=int(totals.sum()),

            avg_second_half_goals_scored=float(scored.mean()),
            avg_second_half_goals_conceded=float(conceded.mean()),
            avg_second_half_total_goals=float(totals.mean()),

            over_0_5_rate=float((totals > 0.5).mean()),
            over_1_5_rate=float((totals > 1.5).mean()),
            over_2_5_rate=float((totals > 2.5).mean()),

            under_0_5_rate=float((totals < 0.5).mean()),
            under_1_5_rate=float((totals < 1.5).mean()),

            second_half_btts_rate=float(
                df["SecondHalfBTTS"].mean()
            ),
            second_half_clean_sheets=int((conceded == 0).sum()),
            second_half_failed_to_score=int((scored == 0).sum()),

            home_matches=len(home_data),
            away_matches=len(away_data),

            home_avg_second_half_goals_scored=self._safe_average(
                home_scored
            ),
            away_avg_second_half_goals_scored=self._safe_average(
                away_scored
            ),

            home_avg_second_half_goals_conceded=self._safe_average(
                home_conceded
            ),
            away_avg_second_half_goals_conceded=self._safe_average(
                away_conceded
            ),

            leading_after_second_half=int(
                (df["SecondHalfResult"] == "W").sum()
            ),
            drawing_after_second_half=int(
                (df["SecondHalfResult"] == "D").sum()
            ),
            trailing_after_second_half=int(
                (df["SecondHalfResult"] == "L").sum()
            ),

            recency_weighted_goals_scored=weighted_scored,
            recency_weighted_goals_conceded=weighted_conceded,

            sufficient_data=sufficient_data,
            data_quality=data_quality,
            matches=output_matches,
        )
