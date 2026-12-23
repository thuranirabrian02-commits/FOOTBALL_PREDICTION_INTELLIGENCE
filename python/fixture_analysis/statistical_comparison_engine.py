
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class StatisticalComparisonError(Exception):
    """Raised when statistical comparison cannot be completed."""


@dataclass
class StatisticalComparisonResult:
    """Contains the statistical comparison between two teams."""

    home_team: str
    away_team: str
    comparisons: pd.DataFrame
    home_advantage_score: float
    away_advantage_score: float
    overall_advantage: str
    sufficient_data: bool
    data_quality: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        """Return a concise summary of the comparison."""

        return {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "metrics_compared": len(self.comparisons),
            "home_advantage_score": self.home_advantage_score,
            "away_advantage_score": self.away_advantage_score,
            "overall_advantage": self.overall_advantage,
            "sufficient_data": self.sufficient_data,
            "data_quality": self.data_quality.copy(),
        }


class StatisticalComparisonEngine:
    """
    Compares two teams using their previously calculated statistics.

    Positive normalized differences favour the home team.
    Negative normalized differences favour the away team.

    Metric direction:
        1  = higher values are better
        -1 = lower values are better
    """

    METRIC_DIRECTIONS = {
        # Higher values are better.
        "win_rate": 1,
        "avg_goals_scored": 1,
        "clean_sheet_rate": 1,
        "scoring_consistency": 1,
        "consistency_score": 1,
        "attack_strength_score": 1,
        "availability_score": 1,
        "goal_difference": 1,
        "points_per_game": 1,
        "first_half_goals_scored": 1,
        "second_half_goals_scored": 1,
        "opponent_adjusted_attack": 1,
        "opponent_adjusted_performance": 1,

        # Lower values are better.
        "avg_goals_conceded": -1,
        "failed_to_score_rate": -1,
        "defensive_vulnerability_score": -1,
        "fixture_congestion_score": -1,
        "days_since_last_match": 1,
        "average_rest_days": 1,
        "short_rest_rate": -1,
        "injured_count": -1,
        "suspended_count": -1,
        "key_players_unavailable": -1,
        "total_absence_importance": -1,
        "first_half_goals_conceded": -1,
        "second_half_goals_conceded": -1,
        "opponent_adjusted_defense": 1,
    }

    def __init__(
        self,
        minimum_metrics: int = 3,
        neutral_threshold: float = 0.05,
    ) -> None:
        if (
            isinstance(minimum_metrics, bool)
            or not isinstance(minimum_metrics, int)
            or minimum_metrics < 1
        ):
            raise StatisticalComparisonError(
                "minimum_metrics must be a positive integer."
            )

        if (
            isinstance(neutral_threshold, bool)
            or not isinstance(neutral_threshold, (int, float))
            or not np.isfinite(neutral_threshold)
            or not 0 <= neutral_threshold <= 1
        ):
            raise StatisticalComparisonError(
                "neutral_threshold must be a finite number between 0 and 1."
            )

        self.minimum_metrics = minimum_metrics
        self.neutral_threshold = float(neutral_threshold)

    @staticmethod
    def _validate_team_name(name: str, field: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise StatisticalComparisonError(
                f"{field} must be a non-empty string."
            )

        return name.strip()

    @staticmethod
    def _validate_metrics(metrics: Any, field: str) -> dict[str, Any]:
        if not isinstance(metrics, dict):
            raise StatisticalComparisonError(
                f"{field} must be a dictionary."
            )

        return metrics

    @staticmethod
    def _valid_number(value: Any) -> bool:
        """Return True for finite numeric values, excluding booleans."""

        if isinstance(value, (bool, np.bool_)):
            return False

        if not isinstance(value, (int, float, np.integer, np.floating)):
            return False

        return bool(np.isfinite(value))

    @staticmethod
    def _normalize_difference(
        home_value: float,
        away_value: float,
        direction: int,
    ) -> float:
        """
        Calculate a bounded, direction-adjusted difference.

        A denominator of at least 1 prevents unstable results when
        comparing small values or values close to zero.
        """

        denominator = max(
            abs(home_value),
            abs(away_value),
            1.0,
        )

        difference = direction * (home_value - away_value)
        normalized = difference / denominator

        return float(np.clip(normalized, -1.0, 1.0))

    def compare(
        self,
        home_team: str,
        away_team: str,
        home_metrics: dict[str, Any],
        away_metrics: dict[str, Any],
    ) -> StatisticalComparisonResult:
        """Compare shared valid metrics for the two teams."""

        home_team = self._validate_team_name(
            home_team,
            "home_team",
        )
        away_team = self._validate_team_name(
            away_team,
            "away_team",
        )

        if home_team.casefold() == away_team.casefold():
            raise StatisticalComparisonError(
                "Home and away teams must be different."
            )

        home_metrics = self._validate_metrics(
            home_metrics,
            "home_metrics",
        )
        away_metrics = self._validate_metrics(
            away_metrics,
            "away_metrics",
        )

        comparison_rows: list[dict[str, Any]] = []

        shared_metric_names = sorted(
            set(home_metrics).intersection(away_metrics)
        )

        invalid_metric_count = 0

        for metric in shared_metric_names:
            if not isinstance(metric, str) or not metric.strip():
                invalid_metric_count += 1
                continue

            home_value = home_metrics[metric]
            away_value = away_metrics[metric]

            if not self._valid_number(home_value):
                invalid_metric_count += 1
                continue

            if not self._valid_number(away_value):
                invalid_metric_count += 1
                continue

            home_value = float(home_value)
            away_value = float(away_value)

            direction = self.METRIC_DIRECTIONS.get(metric, 1)

            normalized_difference = self._normalize_difference(
                home_value,
                away_value,
                direction,
            )

            raw_difference = home_value - away_value

            if normalized_difference > self.neutral_threshold:
                advantage = "home"
            elif normalized_difference < -self.neutral_threshold:
                advantage = "away"
            else:
                advantage = "neutral"

            comparison_rows.append(
                {
                    "metric": metric,
                    "home_value": home_value,
                    "away_value": away_value,
                    "difference": raw_difference,
                    "normalized_difference": normalized_difference,
                    "direction": direction,
                    "advantage": advantage,
                }
            )

        if not comparison_rows:
            raise StatisticalComparisonError(
                "No shared valid numeric metrics are available."
            )

        comparisons = pd.DataFrame(comparison_rows)

        # Each metric contributes equally to the overall comparison.
        mean_difference = float(
            comparisons["normalized_difference"].mean()
        )

        mean_difference = float(
            np.clip(mean_difference, -1.0, 1.0)
        )

        home_advantage_score = max(mean_difference, 0.0)
        away_advantage_score = max(-mean_difference, 0.0)

        if mean_difference > self.neutral_threshold:
            overall_advantage = "home"
        elif mean_difference < -self.neutral_threshold:
            overall_advantage = "away"
        else:
            overall_advantage = "neutral"

        metrics_compared = len(comparisons)

        sufficient_data = (
            metrics_compared >= self.minimum_metrics
        )

        data_quality = {
            "metrics_compared": metrics_compared,
            "minimum_metrics_required": self.minimum_metrics,
            "sufficient_data": sufficient_data,
            "invalid_shared_metrics": invalid_metric_count,
            "shared_metrics_available": len(shared_metric_names),
            "comparison_coverage": (
                metrics_compared / len(shared_metric_names)
                if shared_metric_names
                else 0.0
            ),
            "missing_home_metrics": sorted(
                set(away_metrics).difference(home_metrics)
            ),
            "missing_away_metrics": sorted(
                set(home_metrics).difference(away_metrics)
            ),
        }

        return StatisticalComparisonResult(
            home_team=home_team,
            away_team=away_team,
            comparisons=comparisons.reset_index(drop=True),
            home_advantage_score=home_advantage_score,
            away_advantage_score=away_advantage_score,
            overall_advantage=overall_advantage,
            sufficient_data=sufficient_data,
            data_quality=data_quality,
        )
