
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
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
from .recent_form_analysis_engine import RecentFormAnalysisEngine
from .goals_trend_analysis_engine import GoalsTrendAnalysisEngine
from .first_half_analysis_engine import FirstHalfAnalysisEngine
from .second_half_analysis_engine import SecondHalfAnalysisEngine
from .opponent_strength_engine import OpponentStrengthEngine
from .team_consistency_engine import TeamConsistencyEngine
from .defensive_vulnerability_engine import DefensiveVulnerabilityEngine
from .attacking_strength_engine import AttackingStrengthEngine
from .fixture_congestion_engine import FixtureCongestionEngine
from .team_news_analysis_engine import TeamNewsAnalysisEngine
from .statistical_comparison_engine import (
    StatisticalComparisonEngine,
    StatisticalComparisonError,
)


class FixtureDeepScanError(Exception):
    """Raised when a fixture deep scan cannot be completed."""


@dataclass
class FixtureDeepScanResult:
    """Complete analytical report for one football fixture."""

    home_team: str
    away_team: str

    head_to_head: Any
    home_performance: Any
    away_performance: Any

    analyses: dict[str, Any]
    statistical_comparison: Any | None

    data_quality: dict[str, Any]
    warnings: list[str]
    sufficient_data: bool

    data_quality_score: float = 0.0
    signal_conflicts: list[dict[str, Any]] | None = None
    analysis_status: dict[str, Any] | None = None
    point_in_time_validated: bool = False
    fixture_date: str | None = None

    def summary(self) -> dict[str, Any]:
        """Return the complete fixture analysis as a dictionary."""

        def serialize(value: Any) -> Any:
            if value is None:
                return None

            if hasattr(value, "summary") and callable(value.summary):
                return value.summary()

            return value

        return {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "fixture_date": self.fixture_date,
            "head_to_head": serialize(self.head_to_head),
            "home_performance": serialize(self.home_performance),
            "away_performance": serialize(self.away_performance),
            "analyses": {
                name: serialize(result)
                for name, result in self.analyses.items()
            },
            "statistical_comparison": serialize(
                self.statistical_comparison
            ),
            "data_quality": self.data_quality.copy(),
            "data_quality_score": self.data_quality_score,
            "signal_conflicts": (
                self.signal_conflicts.copy()
                if self.signal_conflicts is not None
                else []
            ),
            "analysis_status": (
                self.analysis_status.copy()
                if self.analysis_status is not None
                else {}
            ),
            "point_in_time_validated": self.point_in_time_validated,
            "warnings": self.warnings.copy(),
            "sufficient_data": self.sufficient_data,
        }


class FixtureDeepScanEngine:
    """
    Integrates fixture analysis engines into one analytical workflow.

    The H2H, home-performance and away-performance engines remain
    mandatory. Other analyses are attempted independently.

    When fixture_date is supplied, historical matches dated on or
    after that date are excluded to prevent look-ahead leakage.

    This engine does not predict match outcomes or recommend bets.
    """

    OPTIONAL_ANALYSIS_NAMES = (
        "recent_form",
        "goals_trend",
        "first_half",
        "second_half",
        "opponent_strength",
        "team_consistency",
        "defensive_vulnerability",
        "attacking_strength",
        "fixture_congestion",
        "team_news",
    )

    def __init__(
        self,
        minimum_h2h_matches: int = 3,
        minimum_home_matches: int = 5,
        minimum_away_matches: int = 5,
        max_h2h_matches: int = 10,
        max_team_matches: int = 20,
        recency_decay: float = 0.85,
        minimum_optional_matches: int = 3,
        minimum_comparison_metrics: int = 3,
        neutral_threshold: float = 0.05,
    ) -> None:

        integer_parameters = {
            "minimum_h2h_matches": minimum_h2h_matches,
            "minimum_home_matches": minimum_home_matches,
            "minimum_away_matches": minimum_away_matches,
            "max_h2h_matches": max_h2h_matches,
            "max_team_matches": max_team_matches,
            "minimum_optional_matches": minimum_optional_matches,
            "minimum_comparison_metrics": minimum_comparison_metrics,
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
            or not np.isfinite(recency_decay)
            or not 0 < recency_decay <= 1
        ):
            raise FixtureDeepScanError(
                "recency_decay must be greater than 0 and at most 1."
            )

        if (
            isinstance(neutral_threshold, bool)
            or not isinstance(neutral_threshold, (int, float))
            or not np.isfinite(neutral_threshold)
            or not 0 <= neutral_threshold <= 1
        ):
            raise FixtureDeepScanError(
                "neutral_threshold must be between 0 and 1."
            )

        self.minimum_h2h_matches = minimum_h2h_matches
        self.minimum_home_matches = minimum_home_matches
        self.minimum_away_matches = minimum_away_matches
        self.max_h2h_matches = max_h2h_matches
        self.max_team_matches = max_team_matches
        self.recency_decay = float(recency_decay)
        self.minimum_optional_matches = minimum_optional_matches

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

        self.recent_form_engine = RecentFormAnalysisEngine(
            max_matches=max_team_matches,
            minimum_matches=minimum_optional_matches,
            recency_decay=self.recency_decay,
        )

        self.goals_trend_engine = GoalsTrendAnalysisEngine(
            max_matches=max_team_matches,
            minimum_matches=minimum_optional_matches,
            recency_decay=self.recency_decay,
        )

        self.first_half_engine = FirstHalfAnalysisEngine(
            max_matches=max_team_matches,
            minimum_matches=minimum_optional_matches,
            recency_decay=self.recency_decay,
        )

        self.second_half_engine = SecondHalfAnalysisEngine(
            max_matches=max_team_matches,
            minimum_matches=minimum_optional_matches,
            recency_decay=self.recency_decay,
        )

        self.opponent_strength_engine = OpponentStrengthEngine(
            max_matches=max_team_matches,
            minimum_matches=minimum_optional_matches,
            recency_decay=self.recency_decay,
        )

        self.consistency_engine = TeamConsistencyEngine(
            max_matches=max_team_matches,
            minimum_matches=minimum_optional_matches,
            recency_decay=self.recency_decay,
        )

        self.defensive_engine = DefensiveVulnerabilityEngine(
            max_matches=max_team_matches,
            minimum_matches=minimum_optional_matches,
            recency_decay=self.recency_decay,
        )

        self.attacking_engine = AttackingStrengthEngine(
            max_matches=max_team_matches,
            minimum_matches=minimum_optional_matches,
            recency_decay=self.recency_decay,
        )

        self.congestion_engine = FixtureCongestionEngine(
            minimum_matches=minimum_optional_matches,
        )

        self.news_engine = TeamNewsAnalysisEngine()

        self.comparison_engine = StatisticalComparisonEngine(
            minimum_metrics=minimum_comparison_metrics,
            neutral_threshold=neutral_threshold,
        )

    @staticmethod
    def _validate_team_name(name: str, field_name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise FixtureDeepScanError(
                f"{field_name} must be a non-empty string."
            )
        return name.strip()

    @staticmethod
    def _prepare_historical_matches(
        matches: pd.DataFrame,
        fixture_date: Any,
    ) -> tuple[pd.DataFrame, pd.Timestamp | None, int, int]:
        """
        Validate and apply a strict point-in-time historical cutoff.

        Rows with invalid dates are excluded when a fixture date is
        supplied because their chronological position cannot be trusted.
        """

        if fixture_date is None:
            return matches.copy(), None, 0, 0

        try:
            cutoff = pd.to_datetime(fixture_date, utc=True, errors="raise")
        except (TypeError, ValueError, OverflowError) as exc:
            raise FixtureDeepScanError(
                "fixture_date must be a valid date or timestamp."
            ) from exc

        if pd.isna(cutoff):
            raise FixtureDeepScanError(
                "fixture_date must be a valid date or timestamp."
            )

        parsed_dates = pd.to_datetime(
            matches["date"],
            utc=True,
            errors="coerce",
        )

        invalid_date_count = int(parsed_dates.isna().sum())
        valid_date_mask = parsed_dates.notna()

        before_cutoff_mask = parsed_dates < cutoff
        eligible_mask = valid_date_mask & before_cutoff_mask

        excluded_future_count = int(
            (valid_date_mask & ~before_cutoff_mask).sum()
        )

        filtered = matches.loc[eligible_mask].copy()

        return (
            filtered,
            cutoff,
            invalid_date_count,
            excluded_future_count,
        )

    @staticmethod
    def _extract_comparable_metrics(result: Any) -> dict[str, float]:
        """Extract recognized finite numeric team-strength metrics."""

        if result is None:
            return {}

        values: dict[str, Any] = {}

        if hasattr(result, "__dict__"):
            values.update(vars(result))

        if hasattr(result, "summary") and callable(result.summary):
            try:
                summary = result.summary()
                if isinstance(summary, dict):
                    values.update(summary)
            except Exception:
                pass

        recognized = StatisticalComparisonEngine.METRIC_DIRECTIONS
        metrics: dict[str, float] = {}

        for name, value in values.items():
            if name not in recognized:
                continue

            if isinstance(value, (bool, np.bool_)):
                continue

            if not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                continue

            if not np.isfinite(value):
                continue

            metrics[name] = float(value)

        return metrics

    def _run_optional_analysis(
        self,
        name: str,
        engine: Any,
        matches: pd.DataFrame,
        team: str,
        warnings: list[str],
        fixture_date: Any = None,
        news: pd.DataFrame | None = None,
    ) -> Any | None:
        """Run an optional analysis without interrupting the full scan."""

        try:
            if name == "first_half":
                return engine.analyze(team, matches)

            if name == "second_half":
                return engine.analyze(matches, team)

            if name == "fixture_congestion":
                if fixture_date is None:
                    warnings.append(
                        f"{name}: skipped because fixture_date was not supplied."
                    )
                    return None

                return engine.analyze(matches, team, fixture_date)

            if name == "team_news":
                if news is None:
                    warnings.append(
                        f"{name}: skipped because no team-news dataset was supplied."
                    )
                    return None

                if not isinstance(news, pd.DataFrame):
                    raise ValueError(
                        "news must be a pandas DataFrame."
                    )

                return engine.analyze(news, team, fixture_date)

            return engine.analyze(matches, team)

        except Exception as exc:
            warnings.append(
                f"{name} analysis unavailable for {team}: "
                f"{type(exc).__name__}: {exc}"
            )
            return None

    @staticmethod
    def _build_signal_conflicts(
        comparison_result: Any | None,
    ) -> list[dict[str, Any]]:
        """
        Identify metrics that favour opposing teams.

        These are cross-metric disagreements, not proof that an engine
        is incorrect. They should be reviewed alongside sample sizes.
        """

        if comparison_result is None:
            return []

        comparisons = getattr(
            comparison_result,
            "comparisons",
            None,
        )

        if not isinstance(comparisons, pd.DataFrame):
            return []

        if "advantage" not in comparisons.columns:
            return []

        home_rows = comparisons[
            comparisons["advantage"] == "home"
        ]
        away_rows = comparisons[
            comparisons["advantage"] == "away"
        ]

        if home_rows.empty or away_rows.empty:
            return []

        home_metrics = home_rows["metric"].astype(str).tolist()
        away_metrics = away_rows["metric"].astype(str).tolist()

        return [
            {
                "type": "opposing_metric_signals",
                "home_favouring_metrics": home_metrics,
                "away_favouring_metrics": away_metrics,
                "description": (
                    "Some metrics favour the home team while others "
                    "favour the away team."
                ),
            }
        ]

    def _calculate_data_quality_score(
        self,
        h2h_result: Any,
        home_result: Any,
        away_result: Any,
        optional_status: dict[str, dict[str, Any]],
        comparison_result: Any | None,
        point_in_time_validated: bool,
    ) -> float:
        """
        Calculate a 0-100 data-quality score.

        Weights:
            Mandatory historical sample coverage: 50%
            Optional analysis sufficiency: 25%
            Statistical comparison: 15%
            Point-in-time validation: 10%

        This is a data-quality measure, not a match probability.
        """

        def sample_coverage(result: Any, minimum: int) -> float:
            count = getattr(result, "total_matches", 0)

            if (
                isinstance(count, bool)
                or not isinstance(count, (int, np.integer))
                or count < 0
            ):
                return 0.0

            return min(float(count) / minimum, 1.0)

        mandatory_coverage = np.mean(
            [
                sample_coverage(
                    h2h_result,
                    self.minimum_h2h_matches,
                ),
                sample_coverage(
                    home_result,
                    self.minimum_home_matches,
                ),
                sample_coverage(
                    away_result,
                    self.minimum_away_matches,
                ),
            ]
        )

        optional_values = [
            1.0 if status["status"] == "sufficient" else 0.0
            for status in optional_status.values()
        ]

        optional_coverage = (
            float(np.mean(optional_values))
            if optional_values
            else 0.0
        )

        comparison_coverage = (
            1.0
            if (
                comparison_result is not None
                and bool(
                    getattr(
                        comparison_result,
                        "sufficient_data",
                        False,
                    )
                )
            )
            else 0.0
        )

        score = (
            50.0 * float(mandatory_coverage)
            + 25.0 * optional_coverage
            + 15.0 * comparison_coverage
            + 10.0 * float(point_in_time_validated)
        )

        return round(float(np.clip(score, 0.0, 100.0)), 2)

    def analyze(
        self,
        matches: pd.DataFrame,
        home_team: str,
        away_team: str,
        fixture_date: Any = None,
        news: pd.DataFrame | None = None,
    ) -> FixtureDeepScanResult:
        """Run the integrated analysis for one football fixture."""

        if not isinstance(matches, pd.DataFrame):
            raise FixtureDeepScanError(
                "matches must be a pandas DataFrame."
            )

        home_name = self._validate_team_name(
            home_team,
            "home_team",
        )
        away_name = self._validate_team_name(
            away_team,
            "away_team",
        )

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

        if news is not None and not isinstance(news, pd.DataFrame):
            raise FixtureDeepScanError(
                "news must be a pandas DataFrame when supplied."
            )

        (
            historical_matches,
            parsed_fixture_date,
            invalid_date_count,
            excluded_future_count,
        ) = self._prepare_historical_matches(
            matches,
            fixture_date,
        )

        warnings: list[str] = []

        point_in_time_validated = parsed_fixture_date is not None

        if not point_in_time_validated:
            warnings.append(
                "Point-in-time validation was not performed because "
                "fixture_date was not supplied."
            )

        if invalid_date_count:
            warnings.append(
                f"{invalid_date_count} historical rows had invalid dates "
                "and were excluded."
            )

        if excluded_future_count:
            warnings.append(
                f"{excluded_future_count} matches dated on or after "
                "the fixture date were excluded."
            )

        # Mandatory analyses.
        try:
            h2h_result = self.h2h_engine.analyze(
                historical_matches,
                home_name,
                away_name,
            )

            home_result = self.home_engine.analyze(
                historical_matches,
                home_name,
            )

            away_result = self.away_engine.analyze(
                historical_matches,
                away_name,
            )

        except (
            HeadToHeadAnalysisError,
            HomePerformanceError,
            AwayPerformanceError,
        ) as exc:
            raise FixtureDeepScanError(
                f"Mandatory component analysis failed: {exc}"
            ) from exc

        analyses: dict[str, Any] = {}

        team_engines = {
            "recent_form": self.recent_form_engine,
            "goals_trend": self.goals_trend_engine,
            "first_half": self.first_half_engine,
            "second_half": self.second_half_engine,
            "opponent_strength": self.opponent_strength_engine,
            "team_consistency": self.consistency_engine,
            "defensive_vulnerability": self.defensive_engine,
            "attacking_strength": self.attacking_engine,
            "fixture_congestion": self.congestion_engine,
            "team_news": self.news_engine,
        }

        home_team_results: dict[str, Any] = {}
        away_team_results: dict[str, Any] = {}

        for team, destination in (
            (home_name, home_team_results),
            (away_name, away_team_results),
        ):
            for analysis_name, analysis_engine in team_engines.items():
                result = self._run_optional_analysis(
                    name=analysis_name,
                    engine=analysis_engine,
                    matches=historical_matches,
                    team=team,
                    warnings=warnings,
                    fixture_date=fixture_date,
                    news=news,
                )

                destination[analysis_name] = result

        analyses["home_team"] = home_team_results
        analyses["away_team"] = away_team_results

        # Extract comparable metrics.
        home_metrics: dict[str, float] = {}
        away_metrics: dict[str, float] = {}

        home_metric_sources = {
            "home_performance": home_result,
            **home_team_results,
        }

        away_metric_sources = {
            "away_performance": away_result,
            **away_team_results,
        }

        for result in home_metric_sources.values():
            home_metrics.update(
                self._extract_comparable_metrics(result)
            )

        for result in away_metric_sources.values():
            away_metrics.update(
                self._extract_comparable_metrics(result)
            )

        comparison_result = None

        try:
            comparison_result = self.comparison_engine.compare(
                home_name,
                away_name,
                home_metrics,
                away_metrics,
            )
        except StatisticalComparisonError as exc:
            warnings.append(
                f"Statistical comparison unavailable: {exc}"
            )

        # Mandatory analysis sufficiency.
        h2h_sufficient = bool(h2h_result.sufficient_data)
        home_sufficient = bool(home_result.sufficient_data)
        away_sufficient = bool(away_result.sufficient_data)

        # Detailed status for every optional analysis.
        optional_status: dict[str, dict[str, Any]] = {}

        for team_name, team_results in (
            (home_name, home_team_results),
            (away_name, away_team_results),
        ):
            for analysis_name, result in team_results.items():
                if result is None:
                    status = "unavailable"
                elif bool(
                    getattr(result, "sufficient_data", False)
                ):
                    status = "sufficient"
                else:
                    status = "insufficient"

                key = f"{team_name}:{analysis_name}"

                optional_status[key] = {
                    "available": result is not None,
                    "sufficient": status == "sufficient",
                    "status": status,
                }

                if status == "insufficient":
                    warnings.append(
                        f"{analysis_name} analysis for {team_name} "
                        "ran but reported insufficient data."
                    )

        signal_conflicts = self._build_signal_conflicts(
            comparison_result
        )

        if signal_conflicts:
            warnings.append(
                "Conflicting statistical signals detected between "
                "home-favouring and away-favouring metrics."
            )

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

        comparison_sufficient = (
            bool(comparison_result.sufficient_data)
            if comparison_result is not None
            else False
        )

        data_quality_score = self._calculate_data_quality_score(
            h2h_result=h2h_result,
            home_result=home_result,
            away_result=away_result,
            optional_status=optional_status,
            comparison_result=comparison_result,
            point_in_time_validated=point_in_time_validated,
        )

        sufficient_data = (
            h2h_sufficient
            and home_sufficient
            and away_sufficient
        )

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
            "optional_analyses": optional_status,
            "statistical_comparison_available": (
                comparison_result is not None
            ),
            "statistical_comparison_sufficient": comparison_sufficient,
            "home_comparable_metrics": len(home_metrics),
            "away_comparable_metrics": len(away_metrics),
            "fixture_date_supplied": fixture_date is not None,
            "point_in_time_validated": point_in_time_validated,
            "historical_rows_received": len(matches),
            "historical_rows_used": len(historical_matches),
            "invalid_date_rows_excluded": invalid_date_count,
            "future_or_fixture_date_rows_excluded": excluded_future_count,
            "team_news_supplied": news is not None,
            "data_quality_score": data_quality_score,
            "signal_conflict_count": len(signal_conflicts),
        }

        analysis_status = {
            "mandatory": {
                "head_to_head": (
                    "sufficient" if h2h_sufficient else "insufficient"
                ),
                "home_performance": (
                    "sufficient" if home_sufficient else "insufficient"
                ),
                "away_performance": (
                    "sufficient" if away_sufficient else "insufficient"
                ),
            },
            "optional": optional_status,
            "statistical_comparison": (
                "sufficient"
                if comparison_sufficient
                else (
                    "insufficient"
                    if comparison_result is not None
                    else "unavailable"
                )
            ),
        }

        return FixtureDeepScanResult(
            home_team=home_name,
            away_team=away_name,
            head_to_head=h2h_result,
            home_performance=home_result,
            away_performance=away_result,
            analyses=analyses,
            statistical_comparison=comparison_result,
            data_quality=data_quality,
            warnings=warnings,
            sufficient_data=sufficient_data,
            data_quality_score=data_quality_score,
            signal_conflicts=signal_conflicts,
            analysis_status=analysis_status,
            point_in_time_validated=point_in_time_validated,
            fixture_date=(
                parsed_fixture_date.isoformat()
                if parsed_fixture_date is not None
                else None
            ),
        )
