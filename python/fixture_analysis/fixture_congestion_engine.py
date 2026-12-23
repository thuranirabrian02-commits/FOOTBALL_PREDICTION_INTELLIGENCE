
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class FixtureCongestionError(Exception):
    """Raised when fixture congestion analysis cannot be completed."""


@dataclass
class FixtureCongestionResult:
    team: str
    fixture_date: pd.Timestamp
    matches_analyzed: int
    days_since_last_match: int
    matches_last_7_days: int
    matches_last_14_days: int
    matches_last_30_days: int
    avg_rest_days: float
    minimum_rest_days: int
    short_rest_count: int
    short_rest_rate: float
    is_congested: bool
    congestion_score: float
    recovery_status: str
    sufficient_data: bool
    data_quality: dict[str, Any]
    matches: pd.DataFrame

    def summary(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "fixture_date": self.fixture_date.isoformat(),
            "matches_analyzed": self.matches_analyzed,
            "days_since_last_match": self.days_since_last_match,
            "matches_last_7_days": self.matches_last_7_days,
            "matches_last_14_days": self.matches_last_14_days,
            "matches_last_30_days": self.matches_last_30_days,
            "avg_rest_days": self.avg_rest_days,
            "minimum_rest_days": self.minimum_rest_days,
            "short_rest_count": self.short_rest_count,
            "short_rest_rate": self.short_rest_rate,
            "is_congested": self.is_congested,
            "congestion_score": self.congestion_score,
            "recovery_status": self.recovery_status,
            "sufficient_data": self.sufficient_data,
            "data_quality": self.data_quality,
        }


class FixtureCongestionEngine:
    """Measures historical fixture density and team recovery time."""

    REQUIRED_COLUMNS = {
        "Date",
        "HomeTeam",
        "AwayTeam",
    }

    def __init__(
        self,
        short_rest_days: int = 3,
        congestion_window_days: int = 7,
        minimum_matches: int = 3,
    ) -> None:
        for name, value in (
            ("short_rest_days", short_rest_days),
            ("congestion_window_days", congestion_window_days),
            ("minimum_matches", minimum_matches),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise FixtureCongestionError(
                    f"{name} must be a positive integer."
                )

        if short_rest_days >= congestion_window_days:
            raise FixtureCongestionError(
                "short_rest_days must be less than "
                "congestion_window_days."
            )

        self.short_rest_days = short_rest_days
        self.congestion_window_days = congestion_window_days
        self.minimum_matches = minimum_matches

    @staticmethod
    def _team_key(value: Any) -> str:
        if pd.isna(value):
            return ""
        return "".join(str(value).split()).casefold()

    @staticmethod
    def _parse_date(value: Any, field_name: str) -> pd.Timestamp:
        parsed = pd.to_datetime(value, errors="coerce", utc=True)

        if pd.isna(parsed):
            raise FixtureCongestionError(
                f"{field_name} is invalid or missing."
            )

        return parsed.normalize()

    def analyze(
        self,
        matches: pd.DataFrame,
        team: str,
        fixture_date: Any,
    ) -> FixtureCongestionResult:

        if not isinstance(matches, pd.DataFrame) or matches.empty:
            raise FixtureCongestionError(
                "matches must be a non-empty pandas DataFrame."
            )

        if not isinstance(team, str) or not team.strip():
            raise FixtureCongestionError(
                "team must be a non-empty string."
            )

        missing = self.REQUIRED_COLUMNS.difference(matches.columns)

        if missing:
            raise FixtureCongestionError(
                f"Missing required columns: {sorted(missing)}"
            )

        target_date = self._parse_date(
            fixture_date,
            "fixture_date",
        )

        data = matches.copy()

        if data["HomeTeam"].isna().any() or data["AwayTeam"].isna().any():
            raise FixtureCongestionError(
                "HomeTeam and AwayTeam cannot contain missing values."
            )

        data["_date"] = pd.to_datetime(
            data["Date"],
            errors="coerce",
            utc=True,
        )

        if data["_date"].isna().any():
            raise FixtureCongestionError(
                "Historical matches contain invalid dates."
            )

        data["_date"] = data["_date"].dt.normalize()

        data["_home_key"] = data["HomeTeam"].map(self._team_key)
        data["_away_key"] = data["AwayTeam"].map(self._team_key)

        team_key = self._team_key(team)

        team_matches = data.loc[
            (data["_home_key"] == team_key)
            | (data["_away_key"] == team_key)
        ].copy()

        if team_matches.empty:
            raise FixtureCongestionError(
                f"No historical matches found for team: {team}"
            )

        # Future fixtures involving the selected team must not be
        # included in historical congestion calculations.
        if (team_matches["_date"] > target_date).any():
            raise FixtureCongestionError(
                "Future matches involving the selected team were found."
            )

        team_matches = team_matches.sort_values(
            "_date",
            ascending=False,
            kind="stable",
        )

        # A fixture is identified by its date and participating teams.
        team_matches["_fixture_key"] = list(
            zip(
                team_matches["_date"],
                team_matches["_home_key"],
                team_matches["_away_key"],
            )
        )

        team_matches = team_matches.drop_duplicates(
            subset=["_fixture_key"],
            keep="first",
        )

        team_matches = team_matches.reset_index(drop=True)

        dates = team_matches["_date"]
        count = len(team_matches)

        days_since_last_match = int(
            (target_date - dates.iloc[0]).days
        )

        matches_last_7_days = int(
            ((target_date - dates).dt.days <= 7).sum()
        )

        matches_last_14_days = int(
            ((target_date - dates).dt.days <= 14).sum()
        )

        matches_last_30_days = int(
            ((target_date - dates).dt.days <= 30).sum()
        )

        # Calculate intervals between consecutive historical matches.
        intervals = (
            dates.iloc[:-1].reset_index(drop=True)
            - dates.iloc[1:].reset_index(drop=True)
        ).dt.days

        if len(intervals):
            rest_days = intervals.astype(int).tolist()
            avg_rest_days = float(np.mean(rest_days))
            minimum_rest_days = int(min(rest_days))
            short_rest_count = int(
                (intervals <= self.short_rest_days).sum()
            )
            short_rest_rate = float(
                short_rest_count / len(intervals)
            )
        else:
            rest_days = []
            avg_rest_days = 0.0
            minimum_rest_days = 0
            short_rest_count = 0
            short_rest_rate = 0.0

        # Congestion is identified by repeated short turnarounds or
        # unusually high fixture density.
        is_congested = bool(
            short_rest_count >= 2
            or matches_last_7_days >= 3
        )

        # Higher scores indicate greater scheduling pressure.
        density_component = min(
            matches_last_7_days / 3.0,
            1.0,
        )

        short_rest_component = short_rest_rate

        recovery_component = (
            max(
                0.0,
                1.0 - (
                    days_since_last_match
                    / float(self.congestion_window_days)
                ),
            )
        )

        congestion_score = float(
            0.40 * density_component
            + 0.35 * short_rest_component
            + 0.25 * recovery_component
        )

        congestion_score = float(
            np.clip(congestion_score, 0.0, 1.0)
        )

        if days_since_last_match <= 1:
            recovery_status = "Very limited recovery"
        elif days_since_last_match <= 2:
            recovery_status = "Limited recovery"
        elif days_since_last_match <= 3:
            recovery_status = "Moderate recovery"
        else:
            recovery_status = "Adequate recovery"

        sufficient_data = count >= self.minimum_matches

        quality = {
            "matches_analyzed": count,
            "minimum_matches_required": self.minimum_matches,
            "sufficient_data": sufficient_data,
            "historical_dates_valid": True,
            "future_matches_excluded": True,
            "duplicates_removed": True,
            "date_order_valid": True,
            "rest_intervals_available": len(intervals) > 0,
        }

        output_matches = team_matches.drop(
            columns=[
                "_home_key",
                "_away_key",
                "_fixture_key",
            ]
        ).copy()

        output_matches = output_matches.rename(
            columns={"_date": "ParsedDate"}
        )

        return FixtureCongestionResult(
            team=team.strip(),
            fixture_date=target_date,
            matches_analyzed=count,
            days_since_last_match=days_since_last_match,
            matches_last_7_days=matches_last_7_days,
            matches_last_14_days=matches_last_14_days,
            matches_last_30_days=matches_last_30_days,
            avg_rest_days=avg_rest_days,
            minimum_rest_days=minimum_rest_days,
            short_rest_count=short_rest_count,
            short_rest_rate=short_rest_rate,
            is_congested=is_congested,
            congestion_score=congestion_score,
            recovery_status=recovery_status,
            sufficient_data=sufficient_data,
            data_quality=quality,
            matches=output_matches,
        )
