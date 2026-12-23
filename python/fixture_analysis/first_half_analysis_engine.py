
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


class FirstHalfAnalysisError(Exception):
    """Raised when first-half analysis cannot be completed."""


@dataclass
class FirstHalfAnalysisResult:
    """Contains a team's first-half performance statistics."""

    team: str
    matches_analyzed: int

    first_half_goals_scored: int
    first_half_goals_conceded: int
    total_first_half_goals: int

    avg_first_half_goals_scored: float
    avg_first_half_goals_conceded: float
    avg_first_half_total_goals: float

    over_0_5_rate: float
    over_1_5_rate: float
    over_2_5_rate: float
    under_0_5_rate: float
    under_1_5_rate: float

    first_half_btts_rate: float
    first_half_clean_sheets: int
    first_half_failed_to_score: int

    home_matches: int
    away_matches: int

    home_avg_first_half_goals_scored: float
    away_avg_first_half_goals_scored: float
    home_avg_first_half_goals_conceded: float
    away_avg_first_half_goals_conceded: float

    leading_at_half_time: int
    drawing_at_half_time: int
    trailing_at_half_time: int

    leading_at_half_time_rate: float
    drawing_at_half_time_rate: float
    trailing_at_half_time_rate: float

    recency_weighted_avg_goals_scored: float
    recency_weighted_avg_goals_conceded: float

    sufficient_data: bool
    data_quality: dict[str, Any]
    matches: pd.DataFrame

    def summary(self) -> dict[str, Any]:
        """Return the analysis as a serializable dictionary."""
        result = asdict(self)
        result.pop("matches", None)
        result["matches_analyzed"] = self.matches_analyzed
        return result


class FirstHalfAnalysisEngine:
    """Analyzes first-half performance using historical full-time fixtures."""

    REQUIRED_COLUMNS = {
        "Date",
        "HomeTeam",
        "AwayTeam",
        "HTHG",
        "HTAG",
    }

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
            raise FirstHalfAnalysisError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches <= 0
        ):
            raise FirstHalfAnalysisError(
                "minimum_matches must be a positive integer."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not 0 < recency_decay < 1
        ):
            raise FirstHalfAnalysisError(
                "recency_decay must be greater than 0 and less than 1."
            )

        self.max_matches = max_matches
        self.minimum_matches = minimum_matches
        self.recency_decay = float(recency_decay)

    @staticmethod
    def _team_key(value: Any) -> str:
        """Normalize team names by removing whitespace and case."""
        if not isinstance(value, str):
            return ""
        return "".join(value.split()).casefold()

    @staticmethod
    def _safe_rate(numerator: int | float, denominator: int) -> float:
        if denominator <= 0:
            return 0.0
        return float(numerator / denominator)

    @staticmethod
    def _safe_average(values: pd.Series) -> float:
        if values.empty:
            return 0.0
        return float(values.mean())

    def analyze(
        self,
        team: str,
        matches: pd.DataFrame,
    ) -> FirstHalfAnalysisResult:
        """Analyze the team's first-half performance."""

        if not isinstance(team, str) or not team.strip():
            raise FirstHalfAnalysisError("A valid team name is required.")

        if not isinstance(matches, pd.DataFrame):
            raise FirstHalfAnalysisError(
                "matches must be a pandas DataFrame."
            )

        if matches.empty:
            raise FirstHalfAnalysisError("The matches DataFrame is empty.")

        missing_columns = self.REQUIRED_COLUMNS.difference(matches.columns)
        if missing_columns:
            raise FirstHalfAnalysisError(
                "Missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        data = matches.copy()

        target_key = self._team_key(team)

        home_keys = data["HomeTeam"].map(self._team_key)
        away_keys = data["AwayTeam"].map(self._team_key)

        data = data.loc[
            (home_keys == target_key) | (away_keys == target_key)
        ].copy()

        if data.empty:
            raise FirstHalfAnalysisError(
                f"No matches found for team: {team}"
            )

        original_team_matches = len(data)

        data["Date"] = pd.to_datetime(
            data["Date"],
            errors="coerce",
            utc=True,
        )

        data["HTHG"] = pd.to_numeric(data["HTHG"], errors="coerce")
        data["HTAG"] = pd.to_numeric(data["HTAG"], errors="coerce")

        valid_dates = data["Date"].notna()

        valid_scores = (
            data["HTHG"].notna()
            & data["HTAG"].notna()
            & (data["HTHG"] >= 0)
            & (data["HTAG"] >= 0)
            & (data["HTHG"] % 1 == 0)
            & (data["HTAG"] % 1 == 0)
        )

        data = data.loc[valid_dates & valid_scores].copy()

        invalid_rows = original_team_matches - len(data)

        if data.empty:
            raise FirstHalfAnalysisError(
                "No valid first-half match records remain."
            )

        # Remove repeated fixtures.
        data["_home_key"] = data["HomeTeam"].map(self._team_key)
        data["_away_key"] = data["AwayTeam"].map(self._team_key)

        data = data.drop_duplicates(
            subset=["Date", "_home_key", "_away_key"],
            keep="first",
        )

        duplicate_rows = (
            original_team_matches - invalid_rows - len(data)
        )

        data = data.sort_values(
            "Date",
            ascending=False,
            kind="stable",
        ).head(self.max_matches).copy()

        if data.empty:
            raise FirstHalfAnalysisError(
                "No valid matches available for analysis."
            )

        # Determine the team's first-half goals for and against.
        is_home = data["_home_key"] == target_key

        data["TeamHTGoals"] = np.where(
            is_home,
            data["HTHG"],
            data["HTAG"],
        ).astype(int)

        data["OpponentHTGoals"] = np.where(
            is_home,
            data["HTAG"],
            data["HTHG"],
        ).astype(int)

        data["TotalHTGoals"] = (
            data["HTHG"] + data["HTAG"]
        ).astype(int)

        data["HTResult"] = np.select(
            [
                data["TeamHTGoals"] > data["OpponentHTGoals"],
                data["TeamHTGoals"] == data["OpponentHTGoals"],
            ],
            ["leading", "drawing"],
            default="trailing",
        )

        count = len(data)

        goals_scored = int(data["TeamHTGoals"].sum())
        goals_conceded = int(data["OpponentHTGoals"].sum())
        total_goals = int(data["TotalHTGoals"].sum())

        over_0_5 = int((data["TotalHTGoals"] > 0.5).sum())
        over_1_5 = int((data["TotalHTGoals"] > 1.5).sum())
        over_2_5 = int((data["TotalHTGoals"] > 2.5).sum())

        under_0_5 = int((data["TotalHTGoals"] < 0.5).sum())
        under_1_5 = int((data["TotalHTGoals"] < 1.5).sum())

        btts = int(
            (
                (data["HTHG"] > 0)
                & (data["HTAG"] > 0)
            ).sum()
        )

        clean_sheets = int(
            (data["OpponentHTGoals"] == 0).sum()
        )

        failed_to_score = int(
            (data["TeamHTGoals"] == 0).sum()
        )

        home_data = data.loc[is_home.loc[data.index]]
        away_data = data.loc[~is_home.loc[data.index]]

        home_count = len(home_data)
        away_count = len(away_data)

        leading = int((data["HTResult"] == "leading").sum())
        drawing = int((data["HTResult"] == "drawing").sum())
        trailing = int((data["HTResult"] == "trailing").sum())

        # Newest match receives the largest weight.
        weights = np.power(
            self.recency_decay,
            np.arange(count, dtype=float),
        )
        weights = weights / weights.sum()

        weighted_scored = float(
            np.average(data["TeamHTGoals"].to_numpy(dtype=float),
                       weights=weights)
        )
        weighted_conceded = float(
            np.average(data["OpponentHTGoals"].to_numpy(dtype=float),
                       weights=weights)
        )

        # Remove internal helper columns from the returned match data.
        result_matches = data.drop(
            columns=["_home_key", "_away_key"],
            errors="ignore",
        ).reset_index(drop=True)

        sufficient_data = count >= self.minimum_matches

        data_quality = {
            "matches_found": original_team_matches,
            "matches_analyzed": count,
            "invalid_rows_excluded": invalid_rows,
            "duplicate_rows_removed": duplicate_rows,
            "insufficient_data": not sufficient_data,
            "minimum_matches_required": self.minimum_matches,
            "data_completeness": self._safe_rate(
                count,
                original_team_matches,
            ),
        }

        return FirstHalfAnalysisResult(
            team=team.strip(),
            matches_analyzed=count,

            first_half_goals_scored=goals_scored,
            first_half_goals_conceded=goals_conceded,
            total_first_half_goals=total_goals,

            avg_first_half_goals_scored=self._safe_rate(
                goals_scored, count
            ),
            avg_first_half_goals_conceded=self._safe_rate(
                goals_conceded, count
            ),
            avg_first_half_total_goals=self._safe_rate(
                total_goals, count
            ),

            over_0_5_rate=self._safe_rate(over_0_5, count),
            over_1_5_rate=self._safe_rate(over_1_5, count),
            over_2_5_rate=self._safe_rate(over_2_5, count),
            under_0_5_rate=self._safe_rate(under_0_5, count),
            under_1_5_rate=self._safe_rate(under_1_5, count),

            first_half_btts_rate=self._safe_rate(btts, count),
            first_half_clean_sheets=clean_sheets,
            first_half_failed_to_score=failed_to_score,

            home_matches=home_count,
            away_matches=away_count,

            home_avg_first_half_goals_scored=self._safe_average(
                home_data["TeamHTGoals"]
            ),
            away_avg_first_half_goals_scored=self._safe_average(
                away_data["TeamHTGoals"]
            ),
            home_avg_first_half_goals_conceded=self._safe_average(
                home_data["OpponentHTGoals"]
            ),
            away_avg_first_half_goals_conceded=self._safe_average(
                away_data["OpponentHTGoals"]
            ),

            leading_at_half_time=leading,
            drawing_at_half_time=drawing,
            trailing_at_half_time=trailing,

            leading_at_half_time_rate=self._safe_rate(leading, count),
            drawing_at_half_time_rate=self._safe_rate(drawing, count),
            trailing_at_half_time_rate=self._safe_rate(trailing, count),

            recency_weighted_avg_goals_scored=weighted_scored,
            recency_weighted_avg_goals_conceded=weighted_conceded,

            sufficient_data=sufficient_data,
            data_quality=data_quality,
            matches=result_matches,
        )
