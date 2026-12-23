
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


class GoalsTrendAnalysisError(Exception):
    """Raised when goals trend analysis cannot be completed."""


@dataclass
class GoalsTrendResult:
    """Contains a team's recent goals-trend statistics."""

    team: str
    total_matches: int
    goals_scored: int
    goals_conceded: int
    average_goals_scored: float
    average_goals_conceded: float
    total_match_goals: int
    average_total_goals: float
    over_15: int
    over_15_rate: float
    over_25: int
    over_25_rate: float
    over_35: int
    over_35_rate: float
    under_25: int
    under_25_rate: float
    btts_yes: int
    btts_no: int
    btts_rate: float
    clean_sheets: int
    clean_sheet_rate: float
    failed_to_score: int
    failed_to_score_rate: float
    home_matches: int
    away_matches: int
    home_average_goals_scored: float
    home_average_goals_conceded: float
    home_average_total_goals: float
    away_average_goals_scored: float
    away_average_goals_conceded: float
    away_average_total_goals: float
    weighted_average_goals_scored: float
    weighted_average_goals_conceded: float
    weighted_average_total_goals: float
    goals_scored_std: float
    goals_conceded_std: float
    sufficient_data: bool
    data_quality: dict
    matches: pd.DataFrame = field(default_factory=pd.DataFrame)
    total_goals: int = 0
    total_goals_std: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "total_matches": self.total_matches,
            "goals_scored": self.goals_scored,
            "goals_conceded": self.goals_conceded,
            "average_goals_scored": self.average_goals_scored,
            "average_goals_conceded": self.average_goals_conceded,
            "total_match_goals": self.total_match_goals,
            "total_goals": self.total_goals,
            "average_total_goals": self.average_total_goals,
            "over_15": self.over_15,
            "over_15_rate": self.over_15_rate,
            "over_25": self.over_25,
            "over_25_rate": self.over_25_rate,
            "over_35": self.over_35,
            "over_35_rate": self.over_35_rate,
            "under_25": self.under_25,
            "under_25_rate": self.under_25_rate,
            "btts_yes": self.btts_yes,
            "btts_no": self.btts_no,
            "btts_rate": self.btts_rate,
            "clean_sheets": self.clean_sheets,
            "clean_sheet_rate": self.clean_sheet_rate,
            "failed_to_score": self.failed_to_score,
            "failed_to_score_rate": self.failed_to_score_rate,
            "home_matches": self.home_matches,
            "away_matches": self.away_matches,
            "home_average_goals_scored": self.home_average_goals_scored,
            "home_average_goals_conceded": self.home_average_goals_conceded,
            "home_average_total_goals": self.home_average_total_goals,
            "away_average_goals_scored": self.away_average_goals_scored,
            "away_average_goals_conceded": self.away_average_goals_conceded,
            "away_average_total_goals": self.away_average_total_goals,
            "weighted_average_goals_scored": self.weighted_average_goals_scored,
            "weighted_average_goals_conceded": self.weighted_average_goals_conceded,
            "weighted_average_total_goals": self.weighted_average_total_goals,
            "goals_scored_std": self.goals_scored_std,
            "goals_conceded_std": self.goals_conceded_std,
            "total_goals_std": self.total_goals_std,
            "sufficient_data": self.sufficient_data,
            "data_quality": self.data_quality,
        }


class GoalsTrendAnalysisEngine:
    """Analyzes scoring and conceding trends for a football team."""

    REQUIRED_COLUMNS = {
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    }

    def __init__(
        self,
        max_matches: int = 10,
        minimum_matches: int = 5,
        recency_decay: float = 0.85,
    ) -> None:
        if (
            isinstance(max_matches, bool)
            or not isinstance(max_matches, int)
            or max_matches < 1
        ):
            raise GoalsTrendAnalysisError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches < 1
        ):
            raise GoalsTrendAnalysisError(
                "minimum_matches must be a positive integer."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not np.isfinite(recency_decay)
            or not 0 < recency_decay <= 1
        ):
            raise GoalsTrendAnalysisError(
                "recency_decay must be a number greater than 0 and at most 1."
            )

        self.max_matches = max_matches
        self.minimum_matches = minimum_matches
        self.recency_decay = float(recency_decay)

    @staticmethod
    def _valid_score(value: Any) -> bool:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False

        return bool(
            np.isfinite(number)
            and number >= 0
            and number.is_integer()
        )

    @staticmethod
    def _team_key(value: Any) -> str:
        """Normalize case and remove all whitespace from a team name."""
        if pd.isna(value):
            return ""

        return "".join(str(value).casefold().split())

    @staticmethod
    def _safe_rate(count: int, total: int) -> float:
        return count / total if total else 0.0

    @staticmethod
    def _mean(values: pd.Series) -> float:
        return float(values.mean()) if not values.empty else 0.0

    @staticmethod
    def _weighted_average(
        values: pd.Series,
        decay: float,
    ) -> float:
        if values.empty:
            return 0.0

        weights = np.array(
            [decay ** index for index in range(len(values))],
            dtype=float,
        )

        return float(
            np.average(
                values.to_numpy(dtype=float),
                weights=weights,
            )
        )

    def _empty_result(self, team: str) -> GoalsTrendResult:
        return GoalsTrendResult(
            team=team,
            total_matches=0,
            goals_scored=0,
            goals_conceded=0,
            average_goals_scored=0.0,
            average_goals_conceded=0.0,
            total_match_goals=0,
            average_total_goals=0.0,
            over_15=0,
            over_15_rate=0.0,
            over_25=0,
            over_25_rate=0.0,
            over_35=0,
            over_35_rate=0.0,
            under_25=0,
            under_25_rate=0.0,
            btts_yes=0,
            btts_no=0,
            btts_rate=0.0,
            clean_sheets=0,
            clean_sheet_rate=0.0,
            failed_to_score=0,
            failed_to_score_rate=0.0,
            home_matches=0,
            away_matches=0,
            home_average_goals_scored=0.0,
            home_average_goals_conceded=0.0,
            home_average_total_goals=0.0,
            away_average_goals_scored=0.0,
            away_average_goals_conceded=0.0,
            away_average_total_goals=0.0,
            weighted_average_goals_scored=0.0,
            weighted_average_goals_conceded=0.0,
            weighted_average_total_goals=0.0,
            goals_scored_std=0.0,
            goals_conceded_std=0.0,
            sufficient_data=False,
            data_quality={
                "total_matches": 0,
                "minimum_matches": self.minimum_matches,
                "sufficient_data": False,
            },
            matches=pd.DataFrame(),
            total_goals=0,
            total_goals_std=0.0,
        )

    def analyze(
        self,
        matches: pd.DataFrame,
        team: str,
    ) -> GoalsTrendResult:
        """Analyze the latest available matches involving the requested team."""

        if not isinstance(matches, pd.DataFrame):
            raise GoalsTrendAnalysisError(
                "matches must be a pandas DataFrame."
            )

        if not isinstance(team, str) or not team.strip():
            raise GoalsTrendAnalysisError(
                "team must be a non-empty string."
            )

        missing_columns = self.REQUIRED_COLUMNS.difference(matches.columns)

        if missing_columns:
            raise GoalsTrendAnalysisError(
                "Missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        requested_team = team.strip()
        requested_key = self._team_key(requested_team)

        if matches.empty:
            return self._empty_result(requested_team)

        data = matches.copy()

        # Normalize team names before matching.
        data["_home_key"] = data["home_team"].map(self._team_key)
        data["_away_key"] = data["away_team"].map(self._team_key)

        team_mask = (
            data["_home_key"].eq(requested_key)
            | data["_away_key"].eq(requested_key)
        )

        data = data.loc[team_mask].copy()

        if data.empty:
            return self._empty_result(requested_team)

        # Convert dates and exclude invalid records.
        data["date"] = pd.to_datetime(
            data["date"],
            errors="coerce",
        )

        valid_dates = data["date"].notna()

        valid_scores = (
            data["home_goals"].apply(self._valid_score)
            & data["away_goals"].apply(self._valid_score)
        )

        data = data.loc[valid_dates & valid_scores].copy()

        if data.empty:
            return self._empty_result(requested_team)

        data["home_goals"] = data["home_goals"].astype(int)
        data["away_goals"] = data["away_goals"].astype(int)

        # Remove duplicate fixtures.
        data["_home_key"] = data["home_team"].map(self._team_key)
        data["_away_key"] = data["away_team"].map(self._team_key)

        data = data.drop_duplicates(
            subset=[
                "date",
                "_home_key",
                "_away_key",
            ],
            keep="first",
        )

        # Keep the newest matches first.
        data = data.sort_values(
            "date",
            ascending=False,
            kind="stable",
        ).head(self.max_matches).copy()

        data = data.reset_index(drop=True)

        if data.empty:
            return self._empty_result(requested_team)

        is_home = data["_home_key"].eq(requested_key)

        # Preserve the source spelling of the requested team's name.
        matching_names = (
            data.loc[is_home, "home_team"].tolist()
            + data.loc[~is_home, "away_team"].tolist()
        )

        canonical_team = (
            matching_names[0]
            if matching_names
            else requested_team
        )

        # Reorient every match to the requested team's perspective.
        data["team_goals"] = np.where(
            is_home,
            data["home_goals"],
            data["away_goals"],
        )

        data["opponent_goals"] = np.where(
            is_home,
            data["away_goals"],
            data["home_goals"],
        )

        data["match_goals"] = (
            data["home_goals"] + data["away_goals"]
        )

        scored = data["team_goals"]
        conceded = data["opponent_goals"]
        total_goals = data["match_goals"]

        total = len(data)

        # Separate actual home and away performances.
        home_data = data.loc[is_home]
        away_data = data.loc[~is_home]

        home_scored = home_data["home_goals"]
        home_conceded = home_data["away_goals"]

        away_scored = away_data["away_goals"]
        away_conceded = away_data["home_goals"]

        # Goals-market statistics.
        over_15 = int((total_goals > 1.5).sum())
        over_25 = int((total_goals > 2.5).sum())
        over_35 = int((total_goals > 3.5).sum())
        under_25 = int((total_goals < 2.5).sum())

        btts_yes = int(
            (
                (data["home_goals"] > 0)
                & (data["away_goals"] > 0)
            ).sum()
        )

        btts_no = total - btts_yes

        clean_sheets = int((conceded == 0).sum())
        failed_to_score = int((scored == 0).sum())

        sufficient_data = total >= self.minimum_matches

        # Preserve the cleaned, ordered match records for inspection.
        result_matches = data.drop(
            columns=[
                "_home_key",
                "_away_key",
                "team_goals",
                "opponent_goals",
                "match_goals",
            ],
            errors="ignore",
        ).copy()

        return GoalsTrendResult(
            team=canonical_team,
            total_matches=total,
            goals_scored=int(scored.sum()),
            goals_conceded=int(conceded.sum()),
            average_goals_scored=self._mean(scored),
            average_goals_conceded=self._mean(conceded),
            total_match_goals=int(total_goals.sum()),
            average_total_goals=self._mean(total_goals),
            over_15=over_15,
            over_15_rate=self._safe_rate(over_15, total),
            over_25=over_25,
            over_25_rate=self._safe_rate(over_25, total),
            over_35=over_35,
            over_35_rate=self._safe_rate(over_35, total),
            under_25=under_25,
            under_25_rate=self._safe_rate(under_25, total),
            btts_yes=btts_yes,
            btts_no=btts_no,
            btts_rate=self._safe_rate(btts_yes, total),
            clean_sheets=clean_sheets,
            clean_sheet_rate=self._safe_rate(clean_sheets, total),
            failed_to_score=failed_to_score,
            failed_to_score_rate=self._safe_rate(
                failed_to_score,
                total,
            ),
            home_matches=len(home_data),
            away_matches=len(away_data),
            home_average_goals_scored=self._mean(home_scored),
            home_average_goals_conceded=self._mean(home_conceded),
            home_average_total_goals=self._mean(
                home_data["match_goals"]
            ),
            away_average_goals_scored=self._mean(away_scored),
            away_average_goals_conceded=self._mean(away_conceded),
            away_average_total_goals=self._mean(
                away_data["match_goals"]
            ),
            weighted_average_goals_scored=self._weighted_average(
                scored,
                self.recency_decay,
            ),
            weighted_average_goals_conceded=self._weighted_average(
                conceded,
                self.recency_decay,
            ),
            weighted_average_total_goals=self._weighted_average(
                total_goals,
                self.recency_decay,
            ),
            goals_scored_std=float(scored.std(ddof=0)),
            goals_conceded_std=float(conceded.std(ddof=0)),
            sufficient_data=sufficient_data,
            data_quality={
                "total_matches": total,
                "minimum_matches": self.minimum_matches,
                "sufficient_data": sufficient_data,
            },
            matches=result_matches,
            total_goals=int(total_goals.sum()),
            total_goals_std=float(total_goals.std(ddof=0)),
        )
