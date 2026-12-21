
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


class HeadToHeadAnalysisError(Exception):
    """Raised when head-to-head analysis cannot be completed."""


@dataclass
class HeadToHeadResult:
    """Stores head-to-head statistics from the requested team perspective."""

    matches: pd.DataFrame
    total_matches: int

    home_team_wins: int
    draws: int
    away_team_wins: int

    home_team_win_rate: float
    draw_rate: float
    away_team_win_rate: float

    average_home_team_goals: float
    average_away_team_goals: float

    over_2_5_count: int
    under_2_5_count: int

    btts_yes_count: int
    btts_no_count: int

    over_2_5_rate: float
    btts_yes_rate: float

    weighted_home_team_win_rate: float
    weighted_draw_rate: float
    weighted_away_team_win_rate: float
    weighted_over_2_5_rate: float
    weighted_btts_yes_rate: float

    sufficient_data: bool

    def summary(self) -> dict[str, Any]:
        """Return a dictionary summary of the analysis."""
        return {
            "total_matches": self.total_matches,
            "home_team_wins": self.home_team_wins,
            "draws": self.draws,
            "away_team_wins": self.away_team_wins,
            "home_team_win_rate": self.home_team_win_rate,
            "draw_rate": self.draw_rate,
            "away_team_win_rate": self.away_team_win_rate,
            "average_home_team_goals": self.average_home_team_goals,
            "average_away_team_goals": self.average_away_team_goals,
            "over_2_5_count": self.over_2_5_count,
            "under_2_5_count": self.under_2_5_count,
            "btts_yes_count": self.btts_yes_count,
            "btts_no_count": self.btts_no_count,
            "over_2_5_rate": self.over_2_5_rate,
            "btts_yes_rate": self.btts_yes_rate,
            "weighted_home_team_win_rate": self.weighted_home_team_win_rate,
            "weighted_draw_rate": self.weighted_draw_rate,
            "weighted_away_team_win_rate": self.weighted_away_team_win_rate,
            "weighted_over_2_5_rate": self.weighted_over_2_5_rate,
            "weighted_btts_yes_rate": self.weighted_btts_yes_rate,
            "sufficient_data": self.sufficient_data,
        }


class HeadToHeadAnalysisEngine:
    """Analyzes historical meetings between two football teams."""

    REQUIRED_COLUMNS = [
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    ]

    def __init__(
        self,
        max_matches: int = 10,
        recency_decay: float = 0.85,
        minimum_matches: int = 3,
    ) -> None:
        if (
            isinstance(max_matches, bool)
            or not isinstance(max_matches, int)
            or max_matches < 1
        ):
            raise HeadToHeadAnalysisError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches < 1
        ):
            raise HeadToHeadAnalysisError(
                "minimum_matches must be a positive integer."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not 0 < recency_decay <= 1
        ):
            raise HeadToHeadAnalysisError(
                "recency_decay must be greater than 0 and at most 1."
            )

        self.max_matches = max_matches
        self.recency_decay = float(recency_decay)
        self.minimum_matches = minimum_matches

    @staticmethod
    def _empty_result() -> HeadToHeadResult:
        """Return a consistent result when no valid meetings exist."""
        return HeadToHeadResult(
            matches=pd.DataFrame(
                columns=[
                    "date",
                    "home_team",
                    "away_team",
                    "home_goals",
                    "away_goals",
                    "total_goals",
                    "result",
                    "over_2_5",
                    "btts",
                ]
            ),
            total_matches=0,
            home_team_wins=0,
            draws=0,
            away_team_wins=0,
            home_team_win_rate=0.0,
            draw_rate=0.0,
            away_team_win_rate=0.0,
            average_home_team_goals=0.0,
            average_away_team_goals=0.0,
            over_2_5_count=0,
            under_2_5_count=0,
            btts_yes_count=0,
            btts_no_count=0,
            over_2_5_rate=0.0,
            btts_yes_rate=0.0,
            weighted_home_team_win_rate=0.0,
            weighted_draw_rate=0.0,
            weighted_away_team_win_rate=0.0,
            weighted_over_2_5_rate=0.0,
            weighted_btts_yes_rate=0.0,
            sufficient_data=False,
        )

    def analyze(
        self,
        matches: pd.DataFrame,
        home_team: str,
        away_team: str,
    ) -> HeadToHeadResult:
        """Analyze previous meetings from the requested team perspective."""

        if not isinstance(matches, pd.DataFrame):
            raise HeadToHeadAnalysisError(
                "matches must be a pandas DataFrame."
            )

        if not isinstance(home_team, str) or not home_team.strip():
            raise HeadToHeadAnalysisError(
                "home_team must be a non-empty string."
            )

        if not isinstance(away_team, str) or not away_team.strip():
            raise HeadToHeadAnalysisError(
                "away_team must be a non-empty string."
            )

        home_name = home_team.strip()
        away_name = away_team.strip()

        if home_name.casefold() == away_name.casefold():
            raise HeadToHeadAnalysisError(
                "home_team and away_team must be different teams."
            )

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in matches.columns
        ]

        if missing:
            raise HeadToHeadAnalysisError(
                f"Missing required columns: {missing}"
            )

        if matches.empty:
            return self._empty_result()

        data = matches[self.REQUIRED_COLUMNS].copy()

        # Normalize team names for case-insensitive matching.
        data["_home_normalized"] = (
            data["home_team"].astype("string").str.strip().str.casefold()
        )
        data["_away_normalized"] = (
            data["away_team"].astype("string").str.strip().str.casefold()
        )

        requested_home = home_name.casefold()
        requested_away = away_name.casefold()

        # Keep meetings between the requested teams, regardless of venue.
        relevant = data[
            (
                (data["_home_normalized"] == requested_home)
                & (data["_away_normalized"] == requested_away)
            )
            |
            (
                (data["_home_normalized"] == requested_away)
                & (data["_away_normalized"] == requested_home)
            )
        ].copy()

        if relevant.empty:
            return self._empty_result()

        relevant["date"] = pd.to_datetime(
            relevant["date"],
            errors="coerce",
            utc=True,
        )

        relevant["home_goals"] = pd.to_numeric(
            relevant["home_goals"],
            errors="coerce",
        )

        relevant["away_goals"] = pd.to_numeric(
            relevant["away_goals"],
            errors="coerce",
        )

        # Remove invalid dates and invalid scores.
        relevant = relevant.dropna(
            subset=["date", "home_goals", "away_goals"]
        )

        valid_scores = (
            (relevant["home_goals"] >= 0)
            & (relevant["away_goals"] >= 0)
            & (relevant["home_goals"] % 1 == 0)
            & (relevant["away_goals"] % 1 == 0)
        )

        relevant = relevant.loc[valid_scores].copy()

        if relevant.empty:
            return self._empty_result()

        # Reorient every historical result so that the requested home_team
        # is always represented by home_goals.
        requested_home_played_at_home = (
            relevant["_home_normalized"] == requested_home
        )

        original_home_goals = relevant["home_goals"].copy()
        original_away_goals = relevant["away_goals"].copy()

        relevant["home_goals"] = original_home_goals.where(
            requested_home_played_at_home,
            original_away_goals,
        )

        relevant["away_goals"] = original_away_goals.where(
            requested_home_played_at_home,
            original_home_goals,
        )

        relevant["home_team"] = home_name
        relevant["away_team"] = away_name

        # Newest matches receive the greatest weight.
        relevant = relevant.sort_values(
            "date",
            ascending=False,
            kind="stable",
        ).head(self.max_matches).copy()

        relevant["date"] = (
            relevant["date"].dt.tz_convert(None)
        )

        relevant["home_goals"] = relevant["home_goals"].astype(int)
        relevant["away_goals"] = relevant["away_goals"].astype(int)

        relevant["total_goals"] = (
            relevant["home_goals"] + relevant["away_goals"]
        )

        relevant["result"] = "D"
        relevant.loc[
            relevant["home_goals"] > relevant["away_goals"],
            "result",
        ] = "H"
        relevant.loc[
            relevant["home_goals"] < relevant["away_goals"],
            "result",
        ] = "A"

        relevant["over_2_5"] = relevant["total_goals"] > 2.5
        relevant["btts"] = (
            (relevant["home_goals"] > 0)
            & (relevant["away_goals"] > 0)
        )

        relevant = relevant.drop(
            columns=["_home_normalized", "_away_normalized"],
            errors="ignore",
        ).reset_index(drop=True)

        total = len(relevant)

        home_wins = int((relevant["result"] == "H").sum())
        draws = int((relevant["result"] == "D").sum())
        away_wins = int((relevant["result"] == "A").sum())

        over_count = int(relevant["over_2_5"].sum())
        under_count = total - over_count

        btts_yes = int(relevant["btts"].sum())
        btts_no = total - btts_yes

        weights = [
            self.recency_decay ** index
            for index in range(total)
        ]

        weight_total = sum(weights)

        def weighted_rate(condition: pd.Series) -> float:
            values = condition.astype(float).tolist()
            return float(
                sum(
                    weight * value
                    for weight, value in zip(weights, values)
                ) / weight_total
            )

        return HeadToHeadResult(
            matches=relevant,
            total_matches=total,
            home_team_wins=home_wins,
            draws=draws,
            away_team_wins=away_wins,
            home_team_win_rate=home_wins / total,
            draw_rate=draws / total,
            away_team_win_rate=away_wins / total,
            average_home_team_goals=float(
                relevant["home_goals"].mean()
            ),
            average_away_team_goals=float(
                relevant["away_goals"].mean()
            ),
            over_2_5_count=over_count,
            under_2_5_count=under_count,
            btts_yes_count=btts_yes,
            btts_no_count=btts_no,
            over_2_5_rate=over_count / total,
            btts_yes_rate=btts_yes / total,
            weighted_home_team_win_rate=weighted_rate(
                relevant["result"] == "H"
            ),
            weighted_draw_rate=weighted_rate(
                relevant["result"] == "D"
            ),
            weighted_away_team_win_rate=weighted_rate(
                relevant["result"] == "A"
            ),
            weighted_over_2_5_rate=weighted_rate(
                relevant["over_2_5"]
            ),
            weighted_btts_yes_rate=weighted_rate(
                relevant["btts"]
            ),
            sufficient_data=total >= self.minimum_matches,
        )
