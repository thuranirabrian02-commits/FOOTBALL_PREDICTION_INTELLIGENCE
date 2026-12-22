
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


class RecentFormAnalysisError(Exception):
    """Raised when recent form analysis cannot be completed."""


@dataclass
class RecentFormResult:
    team: str
    matches: pd.DataFrame
    total_matches: int
    wins: int
    draws: int
    losses: int
    points: int
    points_per_game: float
    win_rate: float
    draw_rate: float
    loss_rate: float
    goals_scored: int
    goals_conceded: int
    average_goals_scored: float
    average_goals_conceded: float
    goal_difference: int
    clean_sheets: int
    failed_to_score: int
    over_15: int
    over_25: int
    over_35: int
    btts_yes: int
    btts_no: int
    btts_rate: float
    home_matches: int
    away_matches: int
    weighted_points_per_game: float
    form: str
    sufficient_data: bool
    data_quality: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "total_matches": self.total_matches,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "points": self.points,
            "points_per_game": self.points_per_game,
            "win_rate": self.win_rate,
            "draw_rate": self.draw_rate,
            "loss_rate": self.loss_rate,
            "goals_scored": self.goals_scored,
            "goals_conceded": self.goals_conceded,
            "average_goals_scored": self.average_goals_scored,
            "average_goals_conceded": self.average_goals_conceded,
            "goal_difference": self.goal_difference,
            "clean_sheets": self.clean_sheets,
            "failed_to_score": self.failed_to_score,
            "over_15": self.over_15,
            "over_25": self.over_25,
            "over_35": self.over_35,
            "btts_yes": self.btts_yes,
            "btts_no": self.btts_no,
            "btts_rate": self.btts_rate,
            "home_matches": self.home_matches,
            "away_matches": self.away_matches,
            "weighted_points_per_game": self.weighted_points_per_game,
            "form": self.form,
            "sufficient_data": self.sufficient_data,
            "data_quality": self.data_quality.copy(),
        }


class RecentFormAnalysisEngine:
    """Analyzes a team's most recent completed matches across all venues."""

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
    ):
        if (
            isinstance(max_matches, bool)
            or not isinstance(max_matches, int)
            or max_matches <= 0
        ):
            raise RecentFormAnalysisError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches <= 0
        ):
            raise RecentFormAnalysisError(
                "minimum_matches must be a positive integer."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not 0 < recency_decay <= 1
        ):
            raise RecentFormAnalysisError(
                "recency_decay must be greater than 0 and at most 1."
            )

        self.max_matches = max_matches
        self.minimum_matches = minimum_matches
        self.recency_decay = float(recency_decay)

    @staticmethod
    def _valid_score(value: Any) -> bool:
        if pd.isna(value) or isinstance(value, bool):
            return False

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return False

        return number >= 0 and number.is_integer()

    @staticmethod
    def _safe_rate(numerator: int, denominator: int) -> float:
        if denominator == 0:
            return 0.0
        return numerator / denominator

    def analyze(
        self,
        matches: pd.DataFrame,
        team: str,
    ) -> RecentFormResult:

        if not isinstance(matches, pd.DataFrame):
            raise RecentFormAnalysisError(
                "matches must be a pandas DataFrame."
            )

        if not isinstance(team, str) or not team.strip():
            raise RecentFormAnalysisError(
                "A valid team name is required."
            )

        missing = self.REQUIRED_COLUMNS.difference(matches.columns)
        if missing:
            raise RecentFormAnalysisError(
                f"Missing required columns: {sorted(missing)}"
            )

        data = matches.copy()

        if data.empty:
            return self._build_empty_result(team.strip())

        data["_date"] = pd.to_datetime(
            data["date"], errors="coerce"
        )

        data["_home_goals"] = pd.to_numeric(
            data["home_goals"], errors="coerce"
        )
        data["_away_goals"] = pd.to_numeric(
            data["away_goals"], errors="coerce"
        )

        home_names = data["home_team"].fillna("").astype(str).str.strip()
        away_names = data["away_team"].fillna("").astype(str).str.strip()
        requested = team.strip().casefold()

        is_home = home_names.str.casefold() == requested
        is_away = away_names.str.casefold() == requested

        data = data.loc[is_home | is_away].copy()

        if data.empty:
            return self._build_empty_result(team.strip())

        data["_team_is_home"] = is_home.loc[data.index]

        valid = (
            data["_date"].notna()
            & data["_home_goals"].map(self._valid_score)
            & data["_away_goals"].map(self._valid_score)
        )

        data = data.loc[valid].copy()

        if data.empty:
            return self._build_empty_result(team.strip())

        data = data.drop_duplicates(
            subset=[
                "_date",
                "home_team",
                "away_team",
            ],
            keep="first",
        )

        data = data.sort_values(
            "_date",
            ascending=False,
            kind="stable",
        ).head(self.max_matches).copy()

        data["_team_goals"] = data["_home_goals"].where(
            data["_team_is_home"],
            data["_away_goals"],
        )

        data["_opponent_goals"] = data["_away_goals"].where(
            data["_team_is_home"],
            data["_home_goals"],
        )

        data["_points"] = 0
        data.loc[
            data["_team_goals"] > data["_opponent_goals"],
            "_points",
        ] = 3

        data.loc[
            data["_team_goals"] == data["_opponent_goals"],
            "_points",
        ] = 1

        data["_result"] = "L"
        data.loc[data["_points"] == 3, "_result"] = "W"
        data.loc[data["_points"] == 1, "_result"] = "D"

        total = len(data)

        wins = int((data["_result"] == "W").sum())
        draws = int((data["_result"] == "D").sum())
        losses = int((data["_result"] == "L").sum())

        points = int(data["_points"].sum())

        goals_scored = int(data["_team_goals"].sum())
        goals_conceded = int(data["_opponent_goals"].sum())

        clean_sheets = int(
            (data["_opponent_goals"] == 0).sum()
        )
        failed_to_score = int(
            (data["_team_goals"] == 0).sum()
        )

        total_goals = (
            data["_team_goals"] + data["_opponent_goals"]
        )

        over_15 = int((total_goals > 1.5).sum())
        over_25 = int((total_goals > 2.5).sum())
        over_35 = int((total_goals > 3.5).sum())

        btts_yes = int(
            (
                (data["_team_goals"] > 0)
                & (data["_opponent_goals"] > 0)
            ).sum()
        )

        btts_no = total - btts_yes

        weights = [
            self.recency_decay ** index
            for index in range(total)
        ]

        weight_total = sum(weights)

        weighted_points = sum(
            float(point) * weight
            for point, weight in zip(data["_points"], weights)
        )

        weighted_points_per_game = (
            weighted_points / weight_total
            if weight_total
            else 0.0
        )

        home_matches = int(data["_team_is_home"].sum())
        away_matches = total - home_matches

        sufficient = total >= self.minimum_matches

        result_matches = data.copy()
        result_matches["date"] = result_matches["_date"]

        data_quality = {
            "total_matches": total,
            "minimum_matches": self.minimum_matches,
            "sufficient_data": sufficient,
            "excluded_invalid_rows": int(
                len(matches) - len(data)
            ),
        }

        return RecentFormResult(
            team=team.strip(),
            matches=result_matches,
            total_matches=total,
            wins=wins,
            draws=draws,
            losses=losses,
            points=points,
            points_per_game=points / total,
            win_rate=wins / total,
            draw_rate=draws / total,
            loss_rate=losses / total,
            goals_scored=goals_scored,
            goals_conceded=goals_conceded,
            average_goals_scored=goals_scored / total,
            average_goals_conceded=goals_conceded / total,
            goal_difference=goals_scored - goals_conceded,
            clean_sheets=clean_sheets,
            failed_to_score=failed_to_score,
            over_15=over_15,
            over_25=over_25,
            over_35=over_35,
            btts_yes=btts_yes,
            btts_no=btts_no,
            btts_rate=btts_yes / total,
            home_matches=home_matches,
            away_matches=away_matches,
            weighted_points_per_game=weighted_points_per_game,
            form="".join(data["_result"].tolist()),
            sufficient_data=sufficient,
            data_quality=data_quality,
        )

    def _build_empty_result(self, team: str) -> RecentFormResult:
        data_quality = {
            "total_matches": 0,
            "minimum_matches": self.minimum_matches,
            "sufficient_data": False,
            "excluded_invalid_rows": 0,
        }

        return RecentFormResult(
            team=team,
            matches=pd.DataFrame(),
            total_matches=0,
            wins=0,
            draws=0,
            losses=0,
            points=0,
            points_per_game=0.0,
            win_rate=0.0,
            draw_rate=0.0,
            loss_rate=0.0,
            goals_scored=0,
            goals_conceded=0,
            average_goals_scored=0.0,
            average_goals_conceded=0.0,
            goal_difference=0,
            clean_sheets=0,
            failed_to_score=0,
            over_15=0,
            over_25=0,
            over_35=0,
            btts_yes=0,
            btts_no=0,
            btts_rate=0.0,
            home_matches=0,
            away_matches=0,
            weighted_points_per_game=0.0,
            form="",
            sufficient_data=False,
            data_quality=data_quality,
        )
