
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .head_to_head_analysis_engine import (
    HeadToHeadAnalysisEngine,
    HeadToHeadAnalysisError,
)
from .home_performance_engine import (
    HomePerformanceEngine,
    HomePerformanceError,
)
from .away_performance_engine import (
    AwayPerformanceEngine,
    AwayPerformanceError,
)


class FixtureDeepScanError(Exception):
    """Raised when a fixture deep scan cannot be completed."""


@dataclass
class FixtureDeepScanResult:
    """Combined analysis of a football fixture."""

    home_team: str
    away_team: str

    head_to_head: Any
    home_performance: Any
    away_performance: Any

    data_quality: dict[str, Any]
    warnings: list[str]
    sufficient_data: bool

    def summary(self) -> dict[str, Any]:
        """Return the complete fixture analysis as a dictionary."""

        return {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "head_to_head": self.head_to_head.summary(),
            "home_performance": self.home_performance.summary(),
            "away_performance": self.away_performance.summary(),
            "data_quality": self.data_quality.copy(),
            "warnings": self.warnings.copy(),
            "sufficient_data": self.sufficient_data,
        }


class FixtureDeepScanEngine:
    """
    Combines historical head-to-head, home and away performance.

    This engine does not predict match outcomes or recommend bets.
    It produces a structured analytical foundation for later engines.
    """

    def __init__(
        self,
        minimum_h2h_matches: int = 3,
        minimum_home_matches: int = 5,
        minimum_away_matches: int = 5,
        max_h2h_matches: int = 10,
        max_team_matches: int = 20,
        recency_decay: float = 0.85,
    ) -> None:

        integer_parameters = {
            "minimum_h2h_matches": minimum_h2h_matches,
            "minimum_home_matches": minimum_home_matches,
            "minimum_away_matches": minimum_away_matches,
            "max_h2h_matches": max_h2h_matches,
            "max_team_matches": max_team_matches,
        }

        for name, value in integer_parameters.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise FixtureDeepScanError(
                    f"{name} must be a positive integer."
                )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not 0 < recency_decay <= 1
        ):
            raise FixtureDeepScanError(
                "recency_decay must be greater than 0 and at most 1."
            )

        self.minimum_h2h_matches = minimum_h2h_matches
        self.minimum_home_matches = minimum_home_matches
        self.minimum_away_matches = minimum_away_matches

        self.max_h2h_matches = max_h2h_matches
        self.max_team_matches = max_team_matches
        self.recency_decay = float(recency_decay)

        self.h2h_engine = HeadToHeadAnalysisEngine(
            max_matches=max_h2h_matches,
            recency_decay=self.recency_decay,
            minimum_matches=minimum_h2h_matches,
        )

        self.home_engine = HomePerformanceEngine(
            max_matches=max_team_matches,
            recency_decay=self.recency_decay,
            minimum_matches=minimum_home_matches,
        )

        self.away_engine = AwayPerformanceEngine(
            max_matches=max_team_matches,
            recency_decay=self.recency_decay,
            minimum_matches=minimum_away_matches,
        )

    def analyze(
        self,
        matches: pd.DataFrame,
        home_team: str,
        away_team: str,
    ) -> FixtureDeepScanResult:
        """Run the three component analyses for one fixture."""

        if not isinstance(matches, pd.DataFrame):
            raise FixtureDeepScanError(
                "matches must be a pandas DataFrame."
            )

        if not isinstance(home_team, str) or not home_team.strip():
            raise FixtureDeepScanError(
                "home_team must be a non-empty string."
            )

        if not isinstance(away_team, str) or not away_team.strip():
            raise FixtureDeepScanError(
                "away_team must be a non-empty string."
            )

        home_name = home_team.strip()
        away_name = away_team.strip()

        if home_name.casefold() == away_name.casefold():
            raise FixtureDeepScanError(
                "Home team and away team must be different."
            )

        required_columns = {
            "date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
        }

        missing_columns = required_columns - set(matches.columns)

        if missing_columns:
            raise FixtureDeepScanError(
                "Missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        try:
            h2h_result = self.h2h_engine.analyze(
                matches,
                home_name,
                away_name,
            )

            home_result = self.home_engine.analyze(
                matches,
                home_name,
            )

            away_result = self.away_engine.analyze(
                matches,
                away_name,
            )

        except (
            HeadToHeadAnalysisError,
            HomePerformanceError,
            AwayPerformanceError,
        ) as exc:
            raise FixtureDeepScanError(
                f"Component analysis failed: {exc}"
            ) from exc

        h2h_sufficient = h2h_result.sufficient_data
        home_sufficient = home_result.sufficient_data
        away_sufficient = away_result.sufficient_data

        data_quality = {
            "head_to_head_sufficient": h2h_sufficient,
            "home_performance_sufficient": home_sufficient,
            "away_performance_sufficient": away_sufficient,
            "head_to_head_matches": h2h_result.total_matches,
            "home_performance_matches": home_result.total_matches,
            "away_performance_matches": away_result.total_matches,
            "minimum_h2h_matches": self.minimum_h2h_matches,
            "minimum_home_matches": self.minimum_home_matches,
            "minimum_away_matches": self.minimum_away_matches,
        }

        warnings = []

        if not h2h_sufficient:
            warnings.append(
                "Insufficient head-to-head history: "
                f"{h2h_result.total_matches} matches available; "
                f"{self.minimum_h2h_matches} required."
            )

        if not home_sufficient:
            warnings.append(
                "Insufficient home performance history: "
                f"{home_result.total_matches} matches available; "
                f"{self.minimum_home_matches} required."
            )

        if not away_sufficient:
            warnings.append(
                "Insufficient away performance history: "
                f"{away_result.total_matches} matches available; "
                f"{self.minimum_away_matches} required."
            )

        sufficient_data = (
            h2h_sufficient
            and home_sufficient
            and away_sufficient
        )

        return FixtureDeepScanResult(
            home_team=home_name,
            away_team=away_name,
            head_to_head=h2h_result,
            home_performance=home_result,
            away_performance=away_result,
            data_quality=data_quality,
            warnings=warnings,
            sufficient_data=sufficient_data,
        )
