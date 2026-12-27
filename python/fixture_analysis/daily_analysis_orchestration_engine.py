
"""Orchestrate the daily football fixture analysis workflow.

This engine coordinates existing discovery, freshness, and prioritisation
engines. Fixture analysis and prediction are supplied as callbacks so their
interfaces remain explicit and testable.

This module does not fetch data, create predictions itself, assess betting
value, or place bets.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Callable, Iterable


class DailyAnalysisOrchestrationError(ValueError):
    """Raised when orchestration inputs or dependencies are invalid."""


@dataclass(frozen=True)
class FixtureAnalysisRun:
    fixture_id: str
    status: str
    analysis_result: Any = None
    prediction_result: Any = None
    error: str | None = None


@dataclass(frozen=True)
class DailyAnalysisOrchestrationResult:
    target_date: date
    discovery_result: Any
    freshness_result: Any
    prioritisation_result: Any
    fixture_runs: tuple[FixtureAnalysisRun, ...]
    discovered_count: int
    freshness_blocked: bool
    prioritised_count: int
    analysed_count: int
    predicted_count: int
    failed_count: int
    skipped_count: int
    status: str
    warnings: tuple[str, ...]


class DailyAnalysisOrchestrationEngine:
    """Coordinate the daily discovery-to-prediction workflow."""

    ALLOWED_FRESHNESS_STATUSES = {
        "READY",
        "READY_WITH_WARNINGS",
    }

    PRIORITISED_STATUSES = {
        "PRIORITIZED",
        "PRIORITISED",
    }

    def __init__(
        self,
        *,
        discovery_engine: Any,
        freshness_engine: Any,
        prioritisation_engine: Any,
        continue_on_fixture_error: bool = True,
    ) -> None:
        self._validate_engine(
            discovery_engine,
            "discovery_engine",
            "analyze",
        )
        self._validate_engine(
            freshness_engine,
            "freshness_engine",
            "analyze",
        )
        self._validate_engine(
            prioritisation_engine,
            "prioritisation_engine",
            "analyze",
        )

        if not isinstance(continue_on_fixture_error, bool):
            raise DailyAnalysisOrchestrationError(
                "continue_on_fixture_error must be a boolean."
            )

        self.discovery_engine = discovery_engine
        self.freshness_engine = freshness_engine
        self.prioritisation_engine = prioritisation_engine
        self.continue_on_fixture_error = continue_on_fixture_error

    @staticmethod
    def _validate_engine(
        engine: Any,
        argument_name: str,
        method_name: str,
    ) -> None:
        if engine is None or not callable(
            getattr(engine, method_name, None)
        ):
            raise DailyAnalysisOrchestrationError(
                f"{argument_name} must provide a callable "
                f"{method_name}() method."
            )

    @staticmethod
    def _normalise_date(value: date | str) -> date:
        if isinstance(value, datetime):
            raise DailyAnalysisOrchestrationError(
                "target_date must be a date or ISO date string, "
                "not a datetime."
            )

        if isinstance(value, date):
            return value

        if isinstance(value, str):
            try:
                return date.fromisoformat(value)
            except ValueError as exc:
                raise DailyAnalysisOrchestrationError(
                    "target_date must use YYYY-MM-DD format."
                ) from exc

        raise DailyAnalysisOrchestrationError(
            "target_date must be a date or ISO date string."
        )

    @staticmethod
    def _normalise_as_of(value: datetime) -> datetime:
        if not isinstance(value, datetime):
            raise DailyAnalysisOrchestrationError(
                "as_of must be a datetime."
            )

        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)

        return value.astimezone(timezone.utc)

    @staticmethod
    def _validate_callback(
        callback: Callable[..., Any] | None,
        name: str,
    ) -> None:
        if callback is not None and not callable(callback):
            raise DailyAnalysisOrchestrationError(
                f"{name} must be callable or None."
            )

    @staticmethod
    def _read_required_attribute(
        obj: Any,
        attribute: str,
        source_name: str,
    ) -> Any:
        if not hasattr(obj, attribute):
            raise DailyAnalysisOrchestrationError(
                f"{source_name} result is missing '{attribute}'."
            )
        return getattr(obj, attribute)

    @staticmethod
    def _read_warnings(result: Any, source_name: str) -> list[str]:
        raw_warnings = getattr(result, "warnings", ())

        if raw_warnings is None:
            return []

        if isinstance(raw_warnings, str):
            return [f"{source_name}: {raw_warnings}"]

        try:
            return [
                f"{source_name}: {warning}"
                for warning in raw_warnings
            ]
        except TypeError as exc:
            raise DailyAnalysisOrchestrationError(
                f"{source_name} warnings must be iterable."
            ) from exc

    def analyze(
        self,
        fixtures: Iterable[Any],
        freshness_records: Iterable[Any],
        priority_candidates: Iterable[Any],
        *,
        target_date: date | str,
        as_of: datetime,
        fixture_analysis_callback: Callable[[Any], Any] | None = None,
        prediction_callback: Callable[[Any, Any], Any] | None = None,
    ) -> DailyAnalysisOrchestrationResult:
        """Run discovery, freshness, prioritisation, analysis and prediction.

        Callback contracts:
            fixture_analysis_callback(fixture) -> analysis result
            prediction_callback(fixture, analysis_result) -> prediction result

        A prediction callback is only called after fixture analysis succeeds.
        """

        target_date_value = self._normalise_date(target_date)
        as_of_value = self._normalise_as_of(as_of)

        self._validate_callback(
            fixture_analysis_callback,
            "fixture_analysis_callback",
        )
        self._validate_callback(
            prediction_callback,
            "prediction_callback",
        )

        if (fixture_analysis_callback is None) != (
            prediction_callback is None
        ):
            raise DailyAnalysisOrchestrationError(
                "Provide both fixture_analysis_callback and "
                "prediction_callback, or neither."
            )

        try:
            fixture_list = list(fixtures)
            freshness_list = list(freshness_records)
            candidate_list = list(priority_candidates)
        except TypeError as exc:
            raise DailyAnalysisOrchestrationError(
                "fixtures, freshness_records and priority_candidates "
                "must be iterable."
            ) from exc

        warnings: list[str] = []

        # Stage 1: discover fixtures for the requested date.
        discovery_result = self.discovery_engine.analyze(
            fixture_list,
            target_date=target_date_value,
        )

        discovered_fixtures = self._read_required_attribute(
            discovery_result,
            "fixtures",
            "discovery",
        )
        discovered_ids = {
            str(self._read_required_attribute(
                fixture, "fixture_id", "discovered fixture"
            ))
            for fixture in discovered_fixtures
        }

        warnings.extend(
            self._read_warnings(discovery_result, "discovery")
        )

        # Stage 2: verify data freshness.
        freshness_result = self.freshness_engine.analyze(
            freshness_list,
            as_of=as_of_value,
        )

        freshness_status = str(
            self._read_required_attribute(
                freshness_result,
                "status",
                "freshness",
            )
        ).upper()

        freshness_blocked = (
            freshness_status not in self.ALLOWED_FRESHNESS_STATUSES
        )

        warnings.extend(
            self._read_warnings(freshness_result, "freshness")
        )

        if freshness_blocked:
            warnings.append(
                "Fixture analysis was blocked because the data "
                f"freshness status was {freshness_status}."
            )

        # Stage 3: only prioritise candidates belonging to discovered fixtures.
        matched_candidates = [
            candidate
            for candidate in candidate_list
            if str(getattr(candidate, "fixture_id", ""))
            in discovered_ids
        ]

        unmatched_count = len(candidate_list) - len(matched_candidates)
        if unmatched_count:
            warnings.append(
                f"{unmatched_count} prioritisation candidate(s) did not "
                "match a discovered fixture and were ignored."
            )

        prioritisation_result = self.prioritisation_engine.analyze(
            matched_candidates
        )

        priority_items = self._read_required_attribute(
            prioritisation_result,
            "candidates",
            "prioritisation",
        )

        warnings.extend(
            self._read_warnings(
                prioritisation_result,
                "prioritisation",
            )
        )

        discovered_by_id = {
            str(getattr(fixture, "fixture_id")): fixture
            for fixture in discovered_fixtures
        }

        eligible_ids: list[str] = []
        for item in priority_items:
            fixture_id = str(
                self._read_required_attribute(
                    item, "fixture_id", "prioritisation item"
                )
            )
            item_status = str(
                self._read_required_attribute(
                    item, "status", "prioritisation item"
                )
            ).upper()

            if (
                item_status in self.PRIORITISED_STATUSES
                and fixture_id in discovered_by_id
            ):
                eligible_ids.append(fixture_id)

        # Preserve order while removing any unexpected repeated IDs.
        eligible_ids = list(dict.fromkeys(eligible_ids))

        fixture_runs: list[FixtureAnalysisRun] = []
        analysed_count = 0
        predicted_count = 0
        failed_count = 0
        skipped_count = 0

        if freshness_blocked:
            skipped_count = len(eligible_ids)
            for fixture_id in eligible_ids:
                fixture_runs.append(
                    FixtureAnalysisRun(
                        fixture_id=fixture_id,
                        status="SKIPPED_FRESHNESS_BLOCKED",
                        error="Required data freshness checks did not pass.",
                    )
                )

        elif fixture_analysis_callback is None:
            skipped_count = len(eligible_ids)
            for fixture_id in eligible_ids:
                fixture_runs.append(
                    FixtureAnalysisRun(
                        fixture_id=fixture_id,
                        status="PRIORITISED_NOT_EXECUTED",
                    )
                )
            warnings.append(
                "No fixture analysis or prediction callbacks were supplied; "
                "prioritisation completed but fixture processing was skipped."
            )

        else:
            for fixture_id in eligible_ids:
                fixture = discovered_by_id[fixture_id]

                try:
                    analysis_result = fixture_analysis_callback(fixture)
                    analysed_count += 1

                    prediction_result = prediction_callback(
                        fixture,
                        analysis_result,
                    )
                    predicted_count += 1

                    fixture_runs.append(
                        FixtureAnalysisRun(
                            fixture_id=fixture_id,
                            status="PREDICTED",
                            analysis_result=analysis_result,
                            prediction_result=prediction_result,
                        )
                    )

                except Exception as exc:
                    failed_count += 1
                    fixture_runs.append(
                        FixtureAnalysisRun(
                            fixture_id=fixture_id,
                            status="FAILED",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
                    warnings.append(
                        f"Fixture {fixture_id} failed: "
                        f"{type(exc).__name__}: {exc}"
                    )

                    if not self.continue_on_fixture_error:
                        remaining_ids = eligible_ids[
                            eligible_ids.index(fixture_id) + 1:
                        ]
                        skipped_count += len(remaining_ids)

                        for remaining_id in remaining_ids:
                            fixture_runs.append(
                                FixtureAnalysisRun(
                                    fixture_id=remaining_id,
                                    status="SKIPPED_AFTER_FAILURE",
                                )
                            )
                        break

        prioritised_count = len(eligible_ids)

        if freshness_blocked:
            status = "BLOCKED"
        elif failed_count and predicted_count:
            status = "PARTIAL_SUCCESS"
        elif failed_count:
            status = "FAILED"
        elif predicted_count:
            status = (
                "COMPLETED_WITH_WARNINGS"
                if warnings
                else "COMPLETED"
            )
        elif prioritised_count:
            status = "PRIORITISED_ONLY"
        elif not discovered_fixtures:
            status = "NO_FIXTURES"
        else:
            status = "NO_ELIGIBLE_FIXTURES"

        return DailyAnalysisOrchestrationResult(
            target_date=target_date_value,
            discovery_result=discovery_result,
            freshness_result=freshness_result,
            prioritisation_result=prioritisation_result,
            fixture_runs=tuple(fixture_runs),
            discovered_count=len(discovered_fixtures),
            freshness_blocked=freshness_blocked,
            prioritised_count=prioritised_count,
            analysed_count=analysed_count,
            predicted_count=predicted_count,
            failed_count=failed_count,
            skipped_count=skipped_count,
            status=status,
            warnings=tuple(warnings),
        )
