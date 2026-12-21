
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


class HomePerformanceError(Exception):
    """Raised when home performance analysis cannot be completed."""


@dataclass
class HomePerformanceResult:
    team: str
    matches: pd.DataFrame
    total_matches: int

    wins: int
    draws: int
    losses: int

    win_rate: float
    draw_rate: float
    loss_rate: float
    weighted_win_rate: float

    average_goals_scored: float
    average_goals_conceded: float

    clean_sheets: int
    clean_sheet_rate: float

    failed_to_score: int
    failed_to_score_rate: float

    over_1_5_count: int
    over_2_5_count: int
    over_3_5_count: int
    over_2_5_rate: float

    btts_yes_count: int
    btts_no_count: int
    btts_yes_rate: float

    half_time_data_available: bool
    average_first_half_goals_scored: float
    average_first_half_goals_conceded: float

    sufficient_data: bool

    def summary(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "total_matches": self.total_matches,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "win_rate": self.win_rate,
            "draw_rate": self.draw_rate,
            "loss_rate": self.loss_rate,
            "weighted_win_rate": self.weighted_win_rate,
            "average_goals_scored": self.average_goals_scored,
            "average_goals_conceded": self.average_goals_conceded,
            "clean_sheets": self.clean_sheets,
            "clean_sheet_rate": self.clean_sheet_rate,
            "failed_to_score": self.failed_to_score,
            "failed_to_score_rate": self.failed_to_score_rate,
            "over_1_5_count": self.over_1_5_count,
            "over_2_5_count": self.over_2_5_count,
            "over_3_5_count": self.over_3_5_count,
            "over_2_5_rate": self.over_2_5_rate,
            "btts_yes_count": self.btts_yes_count,
            "btts_no_count": self.btts_no_count,
            "btts_yes_rate": self.btts_yes_rate,
            "half_time_data_available": self.half_time_data_available,
            "average_first_half_goals_scored": (
                self.average_first_half_goals_scored
            ),
            "average_first_half_goals_conceded": (
                self.average_first_half_goals_conceded
            ),
            "sufficient_data": self.sufficient_data,
        }


class HomePerformanceEngine:
    """Analyzes a team's historical performance in home fixtures."""

    REQUIRED_COLUMNS = {
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    }

    def __init__(
        self,
        max_matches: int = 20,
        recency_decay: float = 0.85,
        minimum_matches: int = 5,
    ) -> None:
        if (
            isinstance(max_matches, bool)
            or not isinstance(max_matches, int)
            or max_matches <= 0
        ):
            raise HomePerformanceError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches <= 0
        ):
            raise HomePerformanceError(
                "minimum_matches must be a positive integer."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not 0 < recency_decay <= 1
        ):
            raise HomePerformanceError(
                "recency_decay must be greater than 0 and at most 1."
            )

        self.max_matches = max_matches
        self.recency_decay = float(recency_decay)
        self.minimum_matches = minimum_matches

    @staticmethod
    def _valid_integer_scores(
        values: pd.Series,
    ) -> tuple[pd.Series, pd.Series]:
        numeric = pd.to_numeric(values, errors="coerce")

        valid = (
            numeric.notna()
            & (numeric >= 0)
            & (numeric % 1 == 0)
        )

        return numeric, valid

    @staticmethod
    def _safe_rate(count: int, total: int) -> float:
        return count / total if total else 0.0

    def _empty_result(self, team: str) -> HomePerformanceResult:
        return HomePerformanceResult(
            team=team,
            matches=pd.DataFrame(
                columns=[
                    "date",
                    "home_team",
                    "away_team",
                    "home_goals",
                    "away_goals",
                ]
            ),
            total_matches=0,
            wins=0,
            draws=0,
            losses=0,
            win_rate=0.0,
            draw_rate=0.0,
            loss_rate=0.0,
            weighted_win_rate=0.0,
            average_goals_scored=0.0,
            average_goals_conceded=0.0,
            clean_sheets=0,
            clean_sheet_rate=0.0,
            failed_to_score=0,
            failed_to_score_rate=0.0,
            over_1_5_count=0,
            over_2_5_count=0,
            over_3_5_count=0,
            over_2_5_rate=0.0,
            btts_yes_count=0,
            btts_no_count=0,
            btts_yes_rate=0.0,
            half_time_data_available=False,
            average_first_half_goals_scored=0.0,
            average_first_half_goals_conceded=0.0,
            sufficient_data=False,
        )

    def analyze(
        self,
        matches: pd.DataFrame,
        team: str,
    ) -> HomePerformanceResult:
        if not isinstance(matches, pd.DataFrame):
            raise HomePerformanceError(
                "matches must be a pandas DataFrame."
            )

        if not isinstance(team, str) or not team.strip():
            raise HomePerformanceError(
                "team must be a non-empty string."
            )

        team = team.strip()

        missing = self.REQUIRED_COLUMNS.difference(matches.columns)

        if missing:
            raise HomePerformanceError(
                f"Missing required columns: {sorted(missing)}"
            )

        if matches.empty:
            return self._empty_result(team)

        data = matches.copy()

        # Include only matches where the requested team played at home.
        home_team_names = (
            data["home_team"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.casefold()
        )

        data = data.loc[
            home_team_names == team.casefold()
        ].copy()

        if data.empty:
            return self._empty_result(team)

        # Validate dates.
        data["date"] = pd.to_datetime(
    data["date"],
    errors="coerce",
)

        # Validate full-time scores.
        home_scores, valid_home = self._valid_integer_scores(
            data["home_goals"]
        )

        away_scores, valid_away = self._valid_integer_scores(
            data["away_goals"]
        )

        valid_rows = (
            data["date"].notna()
            & valid_home
            & valid_away
        )

        data = data.loc[valid_rows].copy()

        if data.empty:
            return self._empty_result(team)

        data["home_goals"] = home_scores.loc[data.index].astype(int)
        data["away_goals"] = away_scores.loc[data.index].astype(int)

        # Most recent home matches must be considered first.
        data = data.sort_values(
            "date",
            ascending=False,
            kind="stable",
        ).head(self.max_matches).reset_index(drop=True)

        total = len(data)

        if total == 0:
            return self._empty_result(team)

        # Match outcomes from the requested team's home perspective.
        data["result"] = "D"

        data.loc[
            data["home_goals"] > data["away_goals"],
            "result",
        ] = "W"

        data.loc[
            data["home_goals"] < data["away_goals"],
            "result",
        ] = "L"

        wins = int((data["result"] == "W").sum())
        draws = int((data["result"] == "D").sum())
        losses = int((data["result"] == "L").sum())

        win_rate = self._safe_rate(wins, total)
        draw_rate = self._safe_rate(draws, total)
        loss_rate = self._safe_rate(losses, total)

        # Recency weighting: newest match gets the greatest weight.
        weights = [
            self.recency_decay ** index
            for index in range(total)
        ]

        weighted_outcomes = [
            1.0 if outcome == "W" else 0.0
            for outcome in data["result"]
        ]

        weight_total = sum(weights)

        weighted_win_rate = (
            sum(
                weight * outcome
                for weight, outcome in zip(
                    weights,
                    weighted_outcomes,
                )
            ) / weight_total
            if weight_total
            else 0.0
        )

        # Goals and defensive performance.
        scored = data["home_goals"]
        conceded = data["away_goals"]
        total_goals = scored + conceded

        average_scored = float(scored.mean())
        average_conceded = float(conceded.mean())

        clean_sheets = int((conceded == 0).sum())
        clean_sheet_rate = self._safe_rate(
            clean_sheets,
            total,
        )

        failed_to_score = int((scored == 0).sum())
        failed_to_score_rate = self._safe_rate(
            failed_to_score,
            total,
        )

        over_1_5 = int((total_goals > 1.5).sum())
        over_2_5 = int((total_goals > 2.5).sum())
        over_3_5 = int((total_goals > 3.5).sum())

        over_2_5_rate = self._safe_rate(
            over_2_5,
            total,
        )

        btts_yes = int(
            ((scored > 0) & (conceded > 0)).sum()
        )

        btts_no = total - btts_yes

        btts_yes_rate = self._safe_rate(
            btts_yes,
            total,
        )

        # Half-time statistics are optional.
        ht_home_column = "half_time_home_goals"
        ht_away_column = "half_time_away_goals"

        half_time_available = False
        average_ht_scored = 0.0
        average_ht_conceded = 0.0

        if (
            ht_home_column in data.columns
            and ht_away_column in data.columns
        ):
            ht_home, valid_ht_home = self._valid_integer_scores(
                data[ht_home_column]
            )

            ht_away, valid_ht_away = self._valid_integer_scores(
                data[ht_away_column]
            )

            valid_ht = valid_ht_home & valid_ht_away

            if valid_ht.any():
                half_time_available = True

                average_ht_scored = float(
                    ht_home.loc[valid_ht].mean()
                )

                average_ht_conceded = float(
                    ht_away.loc[valid_ht].mean()
                )

        return HomePerformanceResult(
            team=team,
            matches=data,
            total_matches=total,
            wins=wins,
            draws=draws,
            losses=losses,
            win_rate=win_rate,
            draw_rate=draw_rate,
            loss_rate=loss_rate,
            weighted_win_rate=float(weighted_win_rate),
            average_goals_scored=average_scored,
            average_goals_conceded=average_conceded,
            clean_sheets=clean_sheets,
            clean_sheet_rate=clean_sheet_rate,
            failed_to_score=failed_to_score,
            failed_to_score_rate=failed_to_score_rate,
            over_1_5_count=over_1_5,
            over_2_5_count=over_2_5,
            over_3_5_count=over_3_5,
            over_2_5_rate=over_2_5_rate,
            btts_yes_count=btts_yes,
            btts_no_count=btts_no,
            btts_yes_rate=btts_yes_rate,
            half_time_data_available=half_time_available,
            average_first_half_goals_scored=average_ht_scored,
            average_first_half_goals_conceded=average_ht_conceded,
            sufficient_data=total >= self.minimum_matches,
        )
