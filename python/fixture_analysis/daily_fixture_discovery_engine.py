
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any


class DailyFixtureDiscoveryError(ValueError):
    """Raised when fixture discovery input or configuration is invalid."""


@dataclass(frozen=True)
class DiscoveredFixture:
    fixture_id: str
    competition: str
    home_team: str
    away_team: str
    kickoff: datetime
    status: str


@dataclass(frozen=True)
class DailyFixtureDiscoveryResult:
    target_date: date
    fixtures: tuple[DiscoveredFixture, ...]
    candidate_count: int
    discovered_count: int
    excluded_count: int
    duplicate_count: int
    conflict_count: int
    status: str
    warnings: tuple[str, ...]


class DailyFixtureDiscoveryEngine:
    """Validate, filter, deduplicate, and sort fixtures for one calendar day.

    This engine does not fetch fixtures. It expects fixture records supplied
    by an upstream data collector.

    Naive kickoff datetimes are treated as UTC for sorting. A fixture's
    target-day membership is based on the calendar date written in its
    kickoff datetime; no timezone conversion is applied for date filtering.
    """

    INCLUDED_STATUSES = {
        "SCHEDULED",
        "UPCOMING",
        "NOT_STARTED",
    }

    EXCLUDED_STATUSES = {
        "FINISHED",
        "COMPLETED",
        "CANCELLED",
        "CANCELED",
        "ABANDONED",
        "POSTPONED",
        "SUSPENDED",
        "IN_PLAY",
        "LIVE",
    }

    def __init__(
        self,
        allowed_competitions: set[str] | None = None,
        include_unknown_statuses: bool = False,
    ) -> None:
        if allowed_competitions is not None:
            if not isinstance(allowed_competitions, set):
                raise DailyFixtureDiscoveryError(
                    "allowed_competitions must be a set of non-empty strings or None."
                )

            cleaned_competitions: set[str] = set()

            for competition in allowed_competitions:
                if not isinstance(competition, str) or not competition.strip():
                    raise DailyFixtureDiscoveryError(
                        "allowed_competitions must contain only non-empty strings."
                    )
                cleaned_competitions.add(competition.strip().casefold())

            self.allowed_competitions = cleaned_competitions
        else:
            self.allowed_competitions = None

        if not isinstance(include_unknown_statuses, bool):
            raise DailyFixtureDiscoveryError(
                "include_unknown_statuses must be a boolean."
            )

        self.include_unknown_statuses = include_unknown_statuses

    @staticmethod
    def _get_value(record: Any, field: str) -> Any:
        if isinstance(record, dict):
            return record.get(field)
        return getattr(record, field, None)

    @staticmethod
    def _parse_target_date(value: date | str) -> date:
        if isinstance(value, datetime):
            return value.date()

        if isinstance(value, date):
            return value

        if isinstance(value, str):
            try:
                return date.fromisoformat(value.strip())
            except ValueError as exc:
                raise DailyFixtureDiscoveryError(
                    "target_date must be a valid ISO date in YYYY-MM-DD format."
                ) from exc

        raise DailyFixtureDiscoveryError(
            "target_date must be a date, datetime, or ISO date string."
        )

    @staticmethod
    def _parse_kickoff(value: Any) -> datetime:
        if isinstance(value, datetime):
            return value

        if isinstance(value, str):
            normalized = value.strip()

            if normalized.endswith("Z"):
                normalized = normalized[:-1] + "+00:00"

            try:
                return datetime.fromisoformat(normalized)
            except ValueError as exc:
                raise DailyFixtureDiscoveryError(
                    f"Invalid kickoff datetime: {value!r}."
                ) from exc

        raise DailyFixtureDiscoveryError(
            "kickoff must be a datetime or ISO datetime string."
        )

    @classmethod
    def _normalize_fixture(cls, record: Any) -> DiscoveredFixture:
        if not isinstance(record, dict) and not hasattr(record, "__dict__"):
            raise DailyFixtureDiscoveryError(
                "Each fixture must be a dictionary or an object with fixture fields."
            )

        raw_id = cls._get_value(record, "fixture_id")

        if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
            raise DailyFixtureDiscoveryError(
                "fixture_id must be a non-empty string or integer."
            )

        fixture_id = str(raw_id).strip()

        if not fixture_id:
            raise DailyFixtureDiscoveryError("fixture_id cannot be empty.")

        text_fields: dict[str, str] = {}

        for field in ("competition", "home_team", "away_team"):
            raw_value = cls._get_value(record, field)

            if not isinstance(raw_value, str) or not raw_value.strip():
                raise DailyFixtureDiscoveryError(
                    f"{field} must be a non-empty string."
                )

            text_fields[field] = raw_value.strip()

        if text_fields["home_team"].casefold() == text_fields["away_team"].casefold():
            raise DailyFixtureDiscoveryError(
                "home_team and away_team must be different."
            )

        kickoff = cls._parse_kickoff(cls._get_value(record, "kickoff"))

        raw_status = cls._get_value(record, "status")
        if raw_status is None:
            raw_status = "SCHEDULED"

        if not isinstance(raw_status, str) or not raw_status.strip():
            raise DailyFixtureDiscoveryError(
                "status must be a non-empty string when provided."
            )

        status = raw_status.strip().upper().replace(" ", "_").replace("-", "_")

        return DiscoveredFixture(
            fixture_id=fixture_id,
            competition=text_fields["competition"],
            home_team=text_fields["home_team"],
            away_team=text_fields["away_team"],
            kickoff=kickoff,
            status=status,
        )

    @staticmethod
    def _sort_datetime(value: datetime) -> datetime:
        """Return a comparable UTC datetime, treating naive values as UTC."""
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)

        return value.astimezone(timezone.utc)

    def analyze(
        self,
        fixtures: list[Any],
        *,
        target_date: date | str,
    ) -> DailyFixtureDiscoveryResult:
        if not isinstance(fixtures, list):
            raise DailyFixtureDiscoveryError("fixtures must be provided as a list.")

        parsed_target_date = self._parse_target_date(target_date)

        normalized_fixtures = [
            self._normalize_fixture(record)
            for record in fixtures
        ]

        candidate_count = len(normalized_fixtures)
        warnings: list[str] = []

        # Group by fixture ID before applying date or competition filters.
        # This prevents conflicting records from being silently accepted
        # simply because one version passes a later filter.
        grouped: dict[str, list[DiscoveredFixture]] = {}

        for fixture in normalized_fixtures:
            grouped.setdefault(fixture.fixture_id, []).append(fixture)

        unique_fixtures: list[DiscoveredFixture] = []
        duplicate_count = 0
        conflict_count = 0
        conflicted_ids: set[str] = set()

        for fixture_id, records in grouped.items():
            first_record = records[0]

            if all(record == first_record for record in records):
                unique_fixtures.append(first_record)
                duplicate_count += len(records) - 1
            else:
                conflict_count += 1
                conflicted_ids.add(fixture_id)
                warnings.append(
                    f"Conflicting records found for fixture_id {fixture_id!r}; "
                    "all records with this ID were excluded."
                )

        discovered: list[DiscoveredFixture] = []

        for fixture in unique_fixtures:
            if fixture.fixture_id in conflicted_ids:
                continue

            if fixture.kickoff.date() != parsed_target_date:
                continue

            if self.allowed_competitions is not None:
                if fixture.competition.casefold() not in self.allowed_competitions:
                    continue

            if fixture.status in self.EXCLUDED_STATUSES:
                continue

            if fixture.status not in self.INCLUDED_STATUSES:
                if not self.include_unknown_statuses:
                    warnings.append(
                        f"Fixture {fixture.fixture_id!r} has unknown status "
                        f"{fixture.status!r} and was excluded."
                    )
                    continue

                warnings.append(
                    f"Fixture {fixture.fixture_id!r} has unknown status "
                    f"{fixture.status!r} and was included by configuration."
                )

            discovered.append(fixture)

        discovered.sort(
            key=lambda fixture: (
                self._sort_datetime(fixture.kickoff),
                fixture.competition.casefold(),
                fixture.home_team.casefold(),
                fixture.away_team.casefold(),
                fixture.fixture_id,
            )
        )

        discovered_count = len(discovered)
        excluded_count = candidate_count - discovered_count

        if warnings:
            status = "COMPLETED_WITH_WARNINGS"
        elif not discovered:
            status = "NO_FIXTURES"
        else:
            status = "COMPLETED"

        return DailyFixtureDiscoveryResult(
            target_date=parsed_target_date,
            fixtures=tuple(discovered),
            candidate_count=candidate_count,
            discovered_count=discovered_count,
            excluded_count=excluded_count,
            duplicate_count=duplicate_count,
            conflict_count=conflict_count,
            status=status,
            warnings=tuple(warnings),
        )
