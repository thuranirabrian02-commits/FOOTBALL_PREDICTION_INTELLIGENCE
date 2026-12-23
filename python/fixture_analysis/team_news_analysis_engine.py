
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class TeamNewsAnalysisError(Exception):
    """Raised when team news analysis cannot be completed."""


@dataclass
class TeamNewsAnalysisResult:
    team: str
    fixture_date: pd.Timestamp
    players_reported: int
    verified_reports: int
    unverified_reports: int
    stale_reports: int
    injured_count: int
    suspended_count: int
    doubtful_count: int
    available_count: int
    unknown_count: int
    key_players_unavailable: int
    total_absence_importance: float
    availability_score: float
    sufficient_data: bool
    data_quality: dict[str, Any]
    reports: pd.DataFrame

    def summary(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "fixture_date": self.fixture_date.isoformat(),
            "players_reported": self.players_reported,
            "verified_reports": self.verified_reports,
            "unverified_reports": self.unverified_reports,
            "stale_reports": self.stale_reports,
            "injured_count": self.injured_count,
            "suspended_count": self.suspended_count,
            "doubtful_count": self.doubtful_count,
            "available_count": self.available_count,
            "unknown_count": self.unknown_count,
            "key_players_unavailable": self.key_players_unavailable,
            "total_absence_importance": self.total_absence_importance,
            "availability_score": self.availability_score,
            "sufficient_data": self.sufficient_data,
            "data_quality": self.data_quality,
        }


class TeamNewsAnalysisEngine:
    """Analyzes supplied team-news reports and player availability."""

    REQUIRED_COLUMNS = {
        "Team",
        "Player",
        "Status",
        "Importance",
        "Source",
        "Verified",
        "UpdatedAt",
    }

    VALID_STATUSES = {
        "injured",
        "suspended",
        "doubtful",
        "available",
        "unknown",
    }

    def __init__(
        self,
        freshness_hours: int = 48,
        minimum_verified_importance: int = 4,
    ) -> None:
        if (
            isinstance(freshness_hours, bool)
            or not isinstance(freshness_hours, int)
            or freshness_hours <= 0
        ):
            raise TeamNewsAnalysisError(
                "freshness_hours must be a positive integer."
            )

        if (
            isinstance(minimum_verified_importance, bool)
            or not isinstance(minimum_verified_importance, int)
            or not 1 <= minimum_verified_importance <= 5
        ):
            raise TeamNewsAnalysisError(
                "minimum_verified_importance must be an integer from 1 to 5."
            )

        self.freshness_hours = freshness_hours
        self.minimum_verified_importance = (
            minimum_verified_importance
        )

    @staticmethod
    def _team_key(value: Any) -> str:
        if pd.isna(value):
            return ""
        return "".join(str(value).split()).casefold()

    @staticmethod
    def _parse_datetime(
        value: Any,
        field_name: str,
    ) -> pd.Timestamp:
        parsed = pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
        )

        if pd.isna(parsed):
            raise TeamNewsAnalysisError(
                f"{field_name} contains an invalid or missing date."
            )

        return parsed

    def analyze(
        self,
        news: pd.DataFrame,
        team: str,
        fixture_date: Any,
    ) -> TeamNewsAnalysisResult:

        if not isinstance(news, pd.DataFrame) or news.empty:
            raise TeamNewsAnalysisError(
                "news must be a non-empty pandas DataFrame."
            )

        if not isinstance(team, str) or not team.strip():
            raise TeamNewsAnalysisError(
                "team must be a non-empty string."
            )

        missing = self.REQUIRED_COLUMNS.difference(news.columns)

        if missing:
            raise TeamNewsAnalysisError(
                f"Missing required columns: {sorted(missing)}"
            )

        target_date = self._parse_datetime(
            fixture_date,
            "fixture_date",
        )

        data = news.copy()

        if (
            data["Team"].isna().any()
            or data["Player"].isna().any()
            or data["Source"].isna().any()
        ):
            raise TeamNewsAnalysisError(
                "Team, Player and Source cannot contain missing values."
            )

        for column in ("Player", "Source"):
            if data[column].astype(str).str.strip().eq("").any():
                raise TeamNewsAnalysisError(
                    f"{column} cannot contain empty values."
                )

        data["_team_key"] = data["Team"].map(self._team_key)

        team_key = self._team_key(team)

        team_data = data.loc[
            data["_team_key"] == team_key
        ].copy()

        if team_data.empty:
            raise TeamNewsAnalysisError(
                f"No team news reports found for: {team}"
            )

        # Validate report status.
        data_status = (
            team_data["Status"]
            .astype(str)
            .str.strip()
            .str.casefold()
        )

        invalid_status = ~data_status.isin(self.VALID_STATUSES)

        if invalid_status.any():
            raise TeamNewsAnalysisError(
                "Invalid player status detected. Valid statuses are: "
                f"{sorted(self.VALID_STATUSES)}"
            )

        team_data["Status"] = data_status

        # Validate importance values.
        importance = pd.to_numeric(
            team_data["Importance"],
            errors="coerce",
        )

        if importance.isna().any():
            raise TeamNewsAnalysisError(
                "Importance must contain numeric values from 1 to 5."
            )

        if not np.isfinite(importance.to_numpy(dtype=float)).all():
            raise TeamNewsAnalysisError(
                "Importance contains non-finite values."
            )

        if (
            (importance < 1).any()
            or (importance > 5).any()
            or (importance % 1 != 0).any()
        ):
            raise TeamNewsAnalysisError(
                "Importance must contain whole numbers from 1 to 5."
            )

        team_data["Importance"] = importance.astype(int)

        # Verified must be a genuine boolean, not text such as "yes".
        if not team_data["Verified"].map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).all():
            raise TeamNewsAnalysisError(
                "Verified must contain boolean values."
            )

        team_data["Verified"] = team_data["Verified"].astype(bool)

        team_data["_updated_at"] = pd.to_datetime(
            team_data["UpdatedAt"],
            errors="coerce",
            utc=True,
        )

        if team_data["_updated_at"].isna().any():
            raise TeamNewsAnalysisError(
                "UpdatedAt contains invalid or missing dates."
            )

        if (team_data["_updated_at"] > target_date).any():
            raise TeamNewsAnalysisError(
                "Future report updates cannot be used."
            )

        # Keep the newest report for each player.
        team_data = team_data.sort_values(
            "_updated_at",
            ascending=False,
            kind="stable",
        )

        team_data["_player_key"] = (
            team_data["Player"].astype(str).str.strip().str.casefold()
        )

        team_data = team_data.drop_duplicates(
            subset=["_player_key"],
            keep="first",
        )

        team_data = team_data.reset_index(drop=True)

        age_hours = (
            target_date - team_data["_updated_at"]
        ).dt.total_seconds() / 3600.0

        team_data["_stale"] = age_hours > self.freshness_hours

        stale_reports = int(team_data["_stale"].sum())

        # Only fresh and verified reports affect availability calculations.
        effective = team_data.loc[
            (~team_data["_stale"])
            & team_data["Verified"]
        ].copy()

        verified_reports = len(effective)

        unverified_reports = int(
            (
                (~team_data["Verified"])
                & (~team_data["_stale"])
            ).sum()
        )

        # Count only reports that are fresh and verified.
        injured_count = int(
            (effective["Status"] == "injured").sum()
        )

        suspended_count = int(
            (effective["Status"] == "suspended").sum()
        )

        doubtful_count = int(
            (effective["Status"] == "doubtful").sum()
        )

        available_count = int(
            (effective["Status"] == "available").sum()
        )

        unknown_count = int(
            (effective["Status"] == "unknown").sum()
        )

        unavailable = effective.loc[
            effective["Status"].isin(
                ["injured", "suspended", "doubtful"]
            )
        ]

        total_absence_importance = float(
            (
                unavailable["Importance"]
                * np.where(
                    unavailable["Status"] == "doubtful",
                    0.5,
                    1.0,
                )
            ).sum()
        )

        key_players_unavailable = int(
            (
                unavailable["Importance"]
                >= self.minimum_verified_importance
            ).sum()
        )

        # Importance-weighted availability:
        # confirmed absences count fully; doubtful players count half.
        # Unknown reports do not count as either available or unavailable.
        considered = effective.loc[
            effective["Status"].isin(
                [
                    "injured",
                    "suspended",
                    "doubtful",
                    "available",
                ]
            )
        ].copy()

        if considered.empty:
            availability_score = 1.0
        else:
            weights = considered["Importance"].to_numpy(dtype=float)

            unavailable_weights = np.where(
                considered["Status"].isin(
                    ["injured", "suspended"]
                ),
                weights,
                np.where(
                    considered["Status"] == "doubtful",
                    weights * 0.5,
                    0.0,
                ),
            )

            total_weight = float(weights.sum())

            if total_weight == 0:
                availability_score = 1.0
            else:
                availability_score = float(
                    1.0 - unavailable_weights.sum() / total_weight
                )

        availability_score = float(
            np.clip(availability_score, 0.0, 1.0)
        )

        sufficient_data = verified_reports > 0

        quality = {
            "players_reported": len(team_data),
            "verified_reports": verified_reports,
            "unverified_reports": unverified_reports,
            "stale_reports": stale_reports,
            "freshness_hours": self.freshness_hours,
            "sufficient_data": sufficient_data,
            "duplicate_players_removed": True,
            "future_updates_rejected": True,
            "unknown_status_handled_separately": True,
        }

        output_reports = team_data.drop(
            columns=[
                "_team_key",
                "_player_key",
            ]
        ).copy()

        output_reports = output_reports.rename(
            columns={
                "_updated_at": "ParsedUpdatedAt",
                "_stale": "IsStale",
            }
        )

        return TeamNewsAnalysisResult(
            team=team.strip(),
            fixture_date=target_date,
            players_reported=len(team_data),
            verified_reports=verified_reports,
            unverified_reports=unverified_reports,
            stale_reports=stale_reports,
            injured_count=injured_count,
            suspended_count=suspended_count,
            doubtful_count=doubtful_count,
            available_count=available_count,
            unknown_count=unknown_count,
            key_players_unavailable=key_players_unavailable,
            total_absence_importance=total_absence_importance,
            availability_score=availability_score,
            sufficient_data=sufficient_data,
            data_quality=quality,
            reports=output_reports,
        )
