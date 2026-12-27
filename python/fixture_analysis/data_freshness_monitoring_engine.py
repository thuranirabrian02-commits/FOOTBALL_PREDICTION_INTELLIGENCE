
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from typing import Any


class DataFreshnessMonitoringError(ValueError):
    """Raised when data freshness input or configuration is invalid."""


@dataclass(frozen=True)
class DataFreshnessRecord:
    source_name: str
    data_type: str
    last_updated: datetime | str | None
    max_age_minutes: float
    required: bool = True


@dataclass(frozen=True)
class DataSourceFreshness:
    source_name: str
    data_type: str
    last_updated: datetime | None
    age_minutes: float | None
    max_age_minutes: float
    required: bool
    status: str
    usable: bool
    reason: str


@dataclass(frozen=True)
class DataFreshnessMonitoringResult:
    as_of: datetime
    sources: tuple[DataSourceFreshness, ...]
    source_count: int
    fresh_count: int
    stale_count: int
    missing_timestamp_count: int
    invalid_timestamp_count: int
    required_source_count: int
    unusable_required_count: int
    usable_source_count: int
    status: str
    ready_for_analysis: bool
    warnings: tuple[str, ...]


class DataFreshnessMonitoringEngine:
    """Assess whether supplied data sources are recent enough for analysis.

    This engine does not collect or refresh data. It evaluates timestamps
    supplied by upstream data collectors.

    Naive datetimes are interpreted as UTC. Age is calculated against the
    supplied as_of timestamp, also interpreted as UTC if naive.
    """

    FRESH = "FRESH"
    STALE = "STALE"
    MISSING_TIMESTAMP = "MISSING_TIMESTAMP"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"

    @staticmethod
    def _validate_text(value: Any, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise DataFreshnessMonitoringError(
                f"{field_name} must be a non-empty string."
            )
        return value.strip()

    @staticmethod
    def _normalize_datetime(value: datetime | str) -> datetime:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, str):
            normalized = value.strip()

            if not normalized:
                raise DataFreshnessMonitoringError(
                    "Timestamp cannot be an empty string."
                )

            if normalized.endswith("Z"):
                normalized = normalized[:-1] + "+00:00"

            try:
                parsed = datetime.fromisoformat(normalized)
            except ValueError as exc:
                raise DataFreshnessMonitoringError(
                    f"Invalid ISO datetime: {value!r}."
                ) from exc
        else:
            raise DataFreshnessMonitoringError(
                "Timestamp must be a datetime or ISO datetime string."
            )

        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    @classmethod
    def _get_field(cls, record: Any, field_name: str) -> Any:
        if isinstance(record, dict):
            return record.get(field_name)
        return getattr(record, field_name, None)

    @classmethod
    def _normalize_record(cls, record: Any) -> DataFreshnessRecord:
        if not isinstance(record, dict) and not hasattr(record, "__dict__"):
            raise DataFreshnessMonitoringError(
                "Each source record must be a dictionary or an object."
            )

        source_name = cls._validate_text(
            cls._get_field(record, "source_name"),
            "source_name",
        )
        data_type = cls._validate_text(
            cls._get_field(record, "data_type"),
            "data_type",
        )

        last_updated = cls._get_field(record, "last_updated")
        max_age_minutes = cls._get_field(record, "max_age_minutes")
        required = cls._get_field(record, "required")

        if isinstance(max_age_minutes, bool) or not isinstance(
            max_age_minutes, (int, float)
        ):
            raise DataFreshnessMonitoringError(
                "max_age_minutes must be a positive finite number."
            )

        if not isfinite(float(max_age_minutes)) or max_age_minutes <= 0:
            raise DataFreshnessMonitoringError(
                "max_age_minutes must be a positive finite number."
            )

        if required is None:
            required = True

        if not isinstance(required, bool):
            raise DataFreshnessMonitoringError(
                "required must be a boolean."
            )

        return DataFreshnessRecord(
            source_name=source_name,
            data_type=data_type,
            last_updated=last_updated,
            max_age_minutes=float(max_age_minutes),
            required=required,
        )

    def analyze(
        self,
        records: list[Any],
        *,
        as_of: datetime | str,
    ) -> DataFreshnessMonitoringResult:
        if not isinstance(records, list):
            raise DataFreshnessMonitoringError(
                "records must be provided as a list."
            )

        normalized_as_of = self._normalize_datetime(as_of)

        normalized_records = [
            self._normalize_record(record)
            for record in records
        ]

        results: list[DataSourceFreshness] = []
        warnings: list[str] = []

        fresh_count = 0
        stale_count = 0
        missing_timestamp_count = 0
        invalid_timestamp_count = 0
        required_source_count = 0
        unusable_required_count = 0
        usable_source_count = 0

        for record in normalized_records:
            if record.required:
                required_source_count += 1

            parsed_timestamp: datetime | None = None
            age_minutes: float | None = None

            if record.last_updated is None:
                status = self.MISSING_TIMESTAMP
                usable = False
                reason = "No last_updated timestamp was supplied."
                missing_timestamp_count += 1

            else:
                try:
                    parsed_timestamp = self._normalize_datetime(
                        record.last_updated
                    )
                except DataFreshnessMonitoringError:
                    status = self.INVALID_TIMESTAMP
                    usable = False
                    reason = "The last_updated timestamp is invalid."
                    invalid_timestamp_count += 1
                else:
                    age_seconds = (
                        normalized_as_of - parsed_timestamp
                    ).total_seconds()

                    if age_seconds < -1:
                        status = self.INVALID_TIMESTAMP
                        usable = False
                        reason = (
                            "The last_updated timestamp is in the future."
                        )
                        invalid_timestamp_count += 1
                    else:
                        age_minutes = max(0.0, age_seconds / 60.0)

                        if age_minutes > record.max_age_minutes:
                            status = self.STALE
                            usable = False
                            reason = (
                                f"Data age {age_minutes:.2f} minutes exceeds "
                                f"the allowed {record.max_age_minutes:.2f} minutes."
                            )
                            stale_count += 1
                        else:
                            status = self.FRESH
                            usable = True
                            reason = "Data is within the permitted freshness limit."
                            fresh_count += 1

            if usable:
                usable_source_count += 1
            elif record.required:
                unusable_required_count += 1

            if not usable:
                severity = "Required" if record.required else "Optional"
                warnings.append(
                    f"{severity} source {record.source_name!r} "
                    f"({record.data_type}) is {status}: {reason}"
                )

            results.append(
                DataSourceFreshness(
                    source_name=record.source_name,
                    data_type=record.data_type,
                    last_updated=parsed_timestamp,
                    age_minutes=age_minutes,
                    max_age_minutes=record.max_age_minutes,
                    required=record.required,
                    status=status,
                    usable=usable,
                    reason=reason,
                )
            )

        source_count = len(results)

        if source_count == 0:
            overall_status = "NO_DATA"
            ready_for_analysis = False
            warnings.append("No data sources were supplied for freshness assessment.")
        elif unusable_required_count > 0:
            overall_status = "BLOCKED"
            ready_for_analysis = False
        elif warnings:
            overall_status = "READY_WITH_WARNINGS"
            ready_for_analysis = True
        else:
            overall_status = "READY"
            ready_for_analysis = True

        return DataFreshnessMonitoringResult(
            as_of=normalized_as_of,
            sources=tuple(results),
            source_count=source_count,
            fresh_count=fresh_count,
            stale_count=stale_count,
            missing_timestamp_count=missing_timestamp_count,
            invalid_timestamp_count=invalid_timestamp_count,
            required_source_count=required_source_count,
            unusable_required_count=unusable_required_count,
            usable_source_count=usable_source_count,
            status=overall_status,
            ready_for_analysis=ready_for_analysis,
            warnings=tuple(warnings),
        )
