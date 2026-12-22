from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


class AwayPerformanceError(Exception):
    """Raised when away performance analysis cannot be completed."""


@dataclass
class AwayPerformanceResult:
    """Contains a team's away performance statistics."""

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
        """Return the analysis as a dictionary."""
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


class AwayPerformanceEngine:
    """
    Analyzes a football team's recent away-match performance.

    Only matches where the requested team is the away team are included.
    """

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
            raise AwayPerformanceError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not 0 < recency_decay <= 1
        ):
            raise AwayPerformanceError(
                "recency_decay must be greater than 0 and at most 1."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches <= 0
        ):
            raise AwayPerformanceError(
                "minimum_matches must be a positive integer."
            )

        self.max_matches = max_matches
        self.recency_decay = float(recency_decay)
        self.minimum_matches = minimum_matches

    @staticmethod
    def _valid_score(value: Any) -> bool:
        """Check whether a score is a non-negative integer."""
        if pd.isna(value):
            return False

        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError):
            return False

        return (
            numeric_value >= 0
            and numeric_value.is_integer()
        )

    @staticmethod
    def _rate(count: int, total: int) -> float:
        """Calculate a rate safely."""
        return count / total if total else 0.0

    def analyze(
        self,
        matches: pd.DataFrame,
        team: str,
    ) -> AwayPerformanceResult:
        """Analyze the requested team's away performance."""

        if not isinstance(matches, pd.DataFrame):
            raise AwayPerformanceError(
                "matches must be a pandas DataFrame."
            )

        if not isinstance(team, str) or not team.strip():
            raise AwayPerformanceError(
                "team must be a non-empty string."
            )

        missing_columns = self.REQUIRED_COLUMNS - set(matches.columns)

        if missing_columns:
            raise AwayPerformanceError(
                "Missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        team_name = team.strip()

        if matches.empty:
            selected = matches.copy()
        else:
            data = matches.copy()

            data["date"] = pd.to_datetime(
                data["date"],
                errors="coerce",
            )

            data["_home_team_normalized"] = (
                data["home_team"].astype("string").str.strip().str.casefold()
            )

            data["_away_team_normalized"] = (
                data["away_team"].astype("string").str.strip().str.casefold()
            )

            data["_home_score_valid"] = data["home_goals"].apply(
                self._valid_score
            )

            data["_away_score_valid"] = data["away_goals"].apply(
                self._valid_score
            )

            target = team_name.casefold()

            # Only include matches in which the requested team
            # actually played away.
            selected = data[
                (data["_away_team_normalized"] == target)
                & data["date"].notna()
                & data["_home_score_valid"]
                & data["_away_score_valid"]
            ].copy()

            selected["home_goals"] = selected["home_goals"].astype(int)
            selected["away_goals"] = selected["away_goals"].astype(int)

            selected = selected.sort_values(
                "date",
                ascending=False,
                kind="stable",
            )

            selected = selected.head(self.max_matches).copy()

            selected = selected.drop(
                columns=[
                    "_home_team_normalized",
                    "_away_team_normalized",
                    "_home_score_valid",
                    "_away_score_valid",
                ],
                errors="ignore",
            )

        total = len(selected)

        if total:
            home_goals = selected["home_goals"]
            away_goals = selected["away_goals"]

            # Results are calculated from the away team's perspective.
            wins = int((away_goals > home_goals).sum())
            draws = int((away_goals == home_goals).sum())
            losses = int((away_goals < home_goals).sum())

            totals = home_goals + away_goals

            clean_sheets = int((home_goals == 0).sum())
            failed_to_score = int((away_goals == 0).sum())

            over_1_5_count = int((totals > 1.5).sum())
            over_2_5_count = int((totals > 2.5).sum())
            over_3_5_count = int((totals > 3.5).sum())

            btts_yes_count = int(
                ((home_goals > 0) & (away_goals > 0)).sum()
            )

            btts_no_count = total - btts_yes_count

            average_goals_scored = float(away_goals.mean())
            average_goals_conceded = float(home_goals.mean())

            # Newest match receives weight 1.0.
            weights = [
                self.recency_decay ** index
                for index in range(total)
            ]

            weighted_wins = sum(
                weight * int(away_score > home_score)
                for weight, away_score, home_score in zip(
                    weights,
                    away_goals.tolist(),
                    home_goals.tolist(),
                )
            )

            weighted_win_rate = (
                weighted_wins / sum(weights)
                if sum(weights)
                else 0.0
            )

        else:
            wins = draws = losses = 0
            clean_sheets = failed_to_score = 0
            over_1_5_count = over_2_5_count = over_3_5_count = 0
            btts_yes_count = btts_no_count = 0
            average_goals_scored = 0.0
            average_goals_conceded = 0.0
            weighted_win_rate = 0.0

        # First-half analysis is optional because some historical
        # datasets do not provide half-time scores.
        ht_columns = {
            "half_time_home_goals",
            "half_time_away_goals",
        }

        half_time_data_available = False
        average_first_half_goals_scored = 0.0
        average_first_half_goals_conceded = 0.0

        if total and ht_columns.issubset(selected.columns):
            ht_home = pd.to_numeric(
                selected["half_time_home_goals"],
                errors="coerce",
            )

            ht_away = pd.to_numeric(
                selected["half_time_away_goals"],
                errors="coerce",
            )

            valid_ht = (
                ht_home.notna()
                & ht_away.notna()
                & (ht_home >= 0)
                & (ht_away >= 0)
                & (ht_home % 1 == 0)
                & (ht_away % 1 == 0)
            )

            if valid_ht.any():
                half_time_data_available = True

                average_first_half_goals_scored = float(
                    ht_away[valid_ht].mean()
                )

                average_first_half_goals_conceded = float(
                    ht_home[valid_ht].mean()
                )

        return AwayPerformanceResult(
            team=team_name,
            matches=selected.reset_index(drop=True),
            total_matches=total,

            wins=wins,
            draws=draws,
            losses=losses,

            win_rate=self._rate(wins, total),
            draw_rate=self._rate(draws, total),
            loss_rate=self._rate(losses, total),
            weighted_win_rate=weighted_win_rate,

            average_goals_scored=average_goals_scored,
            average_goals_conceded=average_goals_conceded,

            clean_sheets=clean_sheets,
            clean_sheet_rate=self._rate(clean_sheets, total),

            failed_to_score=failed_to_score,
            failed_to_score_rate=self._rate(failed_to_score, total),

            over_1_5_count=over_1_5_count,
            over_2_5_count=over_2_5_count,
            over_3_5_count=over_3_5_count,
            over_2_5_rate=self._rate(over_2_5_count, total),

            btts_yes_count=btts_yes_count,
            btts_no_count=btts_no_count,
            btts_yes_rate=self._rate(btts_yes_count, total),

            half_time_data_available=half_time_data_available,
            average_first_half_goals_scored=(
                average_first_half_goals_scored
            ),
            average_first_half_goals_conceded=(
                average_first_half_goals_conceded
            ),

            sufficient_data=total >= self.minimum_matches,
        )