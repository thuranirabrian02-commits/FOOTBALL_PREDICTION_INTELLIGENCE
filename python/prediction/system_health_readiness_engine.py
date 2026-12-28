
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime, timezone
from typing import Any, Mapping


class SystemHealthReadinessError(ValueError):
    """Raised when system health inputs are invalid."""


@dataclass
class SystemHealthCheck:
    name: str
    status: str
    critical: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemHealthReadinessResult:
    readiness_status: str
    ready: bool
    checked_at: str
    total_checks: int
    passed_checks: int
    warning_checks: int
    failed_checks: int
    critical_failures: int
    checks: list[SystemHealthCheck]
    blocking_reasons: list[str]
    warnings: list[str]
    summary: str


class SystemHealthReadinessEngine:
    """
    Evaluates whether the football prediction system is operationally ready.

    This engine checks supplied evidence. It does not independently connect
    to data providers, run backtests, or place bets.
    """

    DEFAULT_REQUIRED_COMPONENTS = (
        "fixture_discovery",
        "data_freshness",
        "fixture_prioritisation",
        "daily_orchestration",
        "prediction",
        "market_selection",
        "accumulator_validation",
        "final_betting_decision",
        "daily_report",
        "daily_prediction_pipeline",
    )

    def __init__(
        self,
        *,
        minimum_backtest_sample_size: int = 100,
        maximum_data_age_minutes: float = 1440.0,
        require_out_of_sample_backtest: bool = True,
        require_calibration_evidence: bool = True,
        required_components: tuple[str, ...] | None = None,
    ) -> None:
        if (
            isinstance(minimum_backtest_sample_size, bool)
            or not isinstance(minimum_backtest_sample_size, int)
            or minimum_backtest_sample_size < 1
        ):
            raise SystemHealthReadinessError(
                "minimum_backtest_sample_size must be a positive integer."
            )

        if (
            isinstance(maximum_data_age_minutes, bool)
            or not isinstance(maximum_data_age_minutes, (int, float))
            or maximum_data_age_minutes <= 0
        ):
            raise SystemHealthReadinessError(
                "maximum_data_age_minutes must be positive."
            )

        if required_components is not None:
            if not isinstance(required_components, tuple):
                raise SystemHealthReadinessError(
                    "required_components must be a tuple."
                )
            if any(
                not isinstance(item, str) or not item.strip()
                for item in required_components
            ):
                raise SystemHealthReadinessError(
                    "Every required component must be a non-empty string."
                )
            if len(set(required_components)) != len(required_components):
                raise SystemHealthReadinessError(
                    "required_components cannot contain duplicates."
                )

        self.minimum_backtest_sample_size = minimum_backtest_sample_size
        self.maximum_data_age_minutes = float(maximum_data_age_minutes)
        self.require_out_of_sample_backtest = require_out_of_sample_backtest
        self.require_calibration_evidence = require_calibration_evidence
        self.required_components = (
            required_components
            if required_components is not None
            else self.DEFAULT_REQUIRED_COMPONENTS
        )

    @staticmethod
    def _to_mapping(value: Any, name: str) -> Mapping[str, Any]:
        if is_dataclass(value) and not isinstance(value, type):
            value = asdict(value)

        if not isinstance(value, Mapping):
            raise SystemHealthReadinessError(
                f"{name} must be a mapping or dataclass."
            )

        return value

    @staticmethod
    def _parse_datetime(value: Any, name: str) -> datetime:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(
                    value.replace("Z", "+00:00")
                )
            except ValueError as exc:
                raise SystemHealthReadinessError(
                    f"{name} must be a valid ISO datetime."
                ) from exc
        else:
            raise SystemHealthReadinessError(
                f"{name} must be a datetime or ISO datetime string."
            )

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _check(
        name: str,
        status: str,
        critical: bool,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> SystemHealthCheck:
        return SystemHealthCheck(
            name=name,
            status=status,
            critical=critical,
            message=message,
            details=details or {},
        )

    def _check_components(
        self,
        component_statuses: Mapping[str, Any],
    ) -> list[SystemHealthCheck]:
        checks = []

        for component in self.required_components:
            if component not in component_statuses:
                checks.append(
                    self._check(
                        f"component:{component}",
                        "FAIL",
                        True,
                        f"Required component '{component}' status was not supplied.",
                    )
                )
                continue

            value = component_statuses[component]

            if isinstance(value, bool):
                available = value
                healthy = value
                message = (
                    "Component reported available."
                    if value
                    else "Component reported unavailable."
                )
                details = {"available": available, "healthy": healthy}

            elif isinstance(value, str):
                normalized = value.strip().upper()
                healthy = normalized in {
                    "AVAILABLE",
                    "HEALTHY",
                    "READY",
                    "OK",
                }
                available = healthy
                message = f"Component status: {value}."
                details = {"reported_status": value}

            elif isinstance(value, Mapping):
                available = value.get("available", False)
                healthy = value.get("healthy", available)

                if not isinstance(available, bool) or not isinstance(
                    healthy, bool
                ):
                    raise SystemHealthReadinessError(
                        f"Component '{component}' available and healthy "
                        "values must be booleans."
                    )

                message = str(
                    value.get(
                        "message",
                        "Component health information supplied.",
                    )
                )
                details = dict(value)

            else:
                raise SystemHealthReadinessError(
                    f"Invalid status supplied for component '{component}'."
                )

            passed = available and healthy

            checks.append(
                self._check(
                    f"component:{component}",
                    "PASS" if passed else "FAIL",
                    True,
                    message,
                    details,
                )
            )

        return checks

    def _check_data_sources(
        self,
        data_sources: list[Mapping[str, Any]],
        as_of: datetime,
    ) -> list[SystemHealthCheck]:
        checks = []

        for index, source in enumerate(data_sources):
            source = self._to_mapping(
                source,
                f"data_sources[{index}]",
            )

            name = source.get("name")
            if not isinstance(name, str) or not name.strip():
                raise SystemHealthReadinessError(
                    f"Data source at index {index} needs a name."
                )

            available = source.get("available")
            if not isinstance(available, bool):
                raise SystemHealthReadinessError(
                    f"Data source '{name}' needs a boolean available value."
                )

            if not available:
                checks.append(
                    self._check(
                        f"data_source:{name}",
                        "FAIL",
                        True,
                        f"Data source '{name}' is unavailable.",
                    )
                )
                continue

            last_updated = source.get("last_updated")
            if last_updated is None:
                checks.append(
                    self._check(
                        f"data_source:{name}",
                        "FAIL",
                        True,
                        f"Data source '{name}' has no update timestamp.",
                    )
                )
                continue

            updated_at = self._parse_datetime(
                last_updated,
                f"data_sources[{index}].last_updated",
            )

            age_minutes = (as_of - updated_at).total_seconds() / 60.0

            if age_minutes < 0:
                checks.append(
                    self._check(
                        f"data_source:{name}",
                        "FAIL",
                        True,
                        f"Data source '{name}' has a future update timestamp.",
                        {"age_minutes": age_minutes},
                    )
                )
                continue

            allowed_age = source.get(
                "maximum_age_minutes",
                self.maximum_data_age_minutes,
            )

            if (
                isinstance(allowed_age, bool)
                or not isinstance(allowed_age, (int, float))
                or allowed_age <= 0
            ):
                raise SystemHealthReadinessError(
                    f"Data source '{name}' maximum_age_minutes "
                    "must be positive."
                )

            fresh = age_minutes <= float(allowed_age)

            checks.append(
                self._check(
                    f"data_source:{name}",
                    "PASS" if fresh else "FAIL",
                    True,
                    (
                        f"Data source '{name}' is available and fresh."
                        if fresh
                        else f"Data source '{name}' is stale."
                    ),
                    {
                        "last_updated": updated_at.isoformat(),
                        "age_minutes": round(age_minutes, 2),
                        "maximum_age_minutes": float(allowed_age),
                    },
                )
            )

        if not checks:
            checks.append(
                self._check(
                    "data_sources",
                    "FAIL",
                    True,
                    "No data source health records were supplied.",
                )
            )

        return checks

    def _check_prediction_evidence(
        self,
        evidence: Mapping[str, Any] | None,
    ) -> list[SystemHealthCheck]:
        if evidence is None:
            evidence = {}

        evidence = self._to_mapping(
            evidence,
            "prediction_evidence",
        )

        checks = []

        completed = evidence.get("backtest_completed", False)
        if not isinstance(completed, bool):
            raise SystemHealthReadinessError(
                "backtest_completed must be a boolean."
            )

        checks.append(
            self._check(
                "prediction:backtest",
                "PASS" if completed else "FAIL",
                True,
                (
                    "Backtest completion was reported."
                    if completed
                    else "No completed backtest evidence was supplied."
                ),
            )
        )

        sample_size = evidence.get("sample_size", 0)
        if (
            isinstance(sample_size, bool)
            or not isinstance(sample_size, int)
            or sample_size < 0
        ):
            raise SystemHealthReadinessError(
                "Prediction evidence sample_size must be a "
                "non-negative integer."
            )

        sufficient_sample = (
            sample_size >= self.minimum_backtest_sample_size
        )

        checks.append(
            self._check(
                "prediction:backtest_sample",
                "PASS" if sufficient_sample else "FAIL",
                True,
                (
                    "Backtest sample size meets the minimum requirement."
                    if sufficient_sample
                    else "Backtest sample size is insufficient."
                ),
                {
                    "sample_size": sample_size,
                    "minimum_required": self.minimum_backtest_sample_size,
                },
            )
        )

        out_of_sample = evidence.get("out_of_sample", False)
        if not isinstance(out_of_sample, bool):
            raise SystemHealthReadinessError(
                "out_of_sample must be a boolean."
            )

        if self.require_out_of_sample_backtest:
            checks.append(
                self._check(
                    "prediction:out_of_sample",
                    "PASS" if out_of_sample else "FAIL",
                    True,
                    (
                        "Out-of-sample validation evidence is available."
                        if out_of_sample
                        else "Out-of-sample validation evidence is missing."
                    ),
                )
            )
        else:
            checks.append(
                self._check(
                    "prediction:out_of_sample",
                    "PASS" if out_of_sample else "WARN",
                    False,
                    (
                        "Out-of-sample validation evidence is available."
                        if out_of_sample
                        else "Out-of-sample validation has not been confirmed."
                    ),
                )
            )

        calibrated = evidence.get("calibration_available", False)
        if not isinstance(calibrated, bool):
            raise SystemHealthReadinessError(
                "calibration_available must be a boolean."
            )

        if self.require_calibration_evidence:
            checks.append(
                self._check(
                    "prediction:calibration",
                    "PASS" if calibrated else "FAIL",
                    True,
                    (
                        "Calibration evidence is available."
                        if calibrated
                        else "Calibration evidence is missing."
                    ),
                )
            )
        else:
            checks.append(
                self._check(
                    "prediction:calibration",
                    "PASS" if calibrated else "WARN",
                    False,
                    (
                        "Calibration evidence is available."
                        if calibrated
                        else "Calibration evidence has not been confirmed."
                    ),
                )
            )

        return checks

    def _check_pipeline(
        self,
        pipeline_result: Any,
    ) -> list[SystemHealthCheck]:
        if pipeline_result is None:
            return [
                self._check(
                    "pipeline:execution",
                    "FAIL",
                    True,
                    "No daily pipeline result was supplied.",
                )
            ]

        pipeline = self._to_mapping(
            pipeline_result,
            "pipeline_result",
        )

        failed_count = pipeline.get("failed_fixture_count", 0)
        successful_count = pipeline.get("successful_fixture_count", 0)

        for field_name, value in (
            ("failed_fixture_count", failed_count),
            ("successful_fixture_count", successful_count),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise SystemHealthReadinessError(
                    f"{field_name} must be a non-negative integer."
                )

        status = str(pipeline.get("status", "")).strip().upper()
        execution_ok = status in {
            "SUCCESS",
            "COMPLETED",
            "COMPLETE",
            "PARTIAL",
        }

        checks = [
            self._check(
                "pipeline:execution",
                "PASS" if execution_ok else "FAIL",
                True,
                (
                    "Daily pipeline execution completed."
                    if execution_ok
                    else "Daily pipeline did not report successful completion."
                ),
                {
                    "status": status,
                    "successful_fixture_count": successful_count,
                    "failed_fixture_count": failed_count,
                },
            )
        ]

        if failed_count > 0:
            checks.append(
                self._check(
                    "pipeline:fixture_failures",
                    "WARN",
                    False,
                    f"{failed_count} fixture(s) failed during processing.",
                    {"failed_fixture_count": failed_count},
                )
            )
        else:
            checks.append(
                self._check(
                    "pipeline:fixture_failures",
                    "PASS",
                    False,
                    "No fixture processing failures were reported.",
                )
            )

        if successful_count == 0:
            checks.append(
                self._check(
                    "pipeline:successful_fixtures",
                    "WARN",
                    False,
                    "No successfully processed fixtures were reported.",
                )
            )

        return checks

    def _check_risk_controls(
        self,
        risk_control_result: Any,
    ) -> list[SystemHealthCheck]:
        if risk_control_result is None:
            return [
                self._check(
                    "risk:controls",
                    "FAIL",
                    True,
                    "No risk-control result was supplied.",
                )
            ]

        risk = self._to_mapping(
            risk_control_result,
            "risk_control_result",
        )

        status = str(
            risk.get(
                "status",
                risk.get("risk_status", ""),
            )
        ).strip().upper()

        approved = risk.get("approved")

        if approved is not None and not isinstance(approved, bool):
            raise SystemHealthReadinessError(
                "Risk-control approved value must be a boolean."
            )

        safe_statuses = {
            "APPROVED",
            "PASS",
            "PASSED",
            "SAFE",
            "READY",
        }

        passed = (
            approved is True
            if approved is not None
            else status in safe_statuses
        )

        return [
            self._check(
                "risk:controls",
                "PASS" if passed else "FAIL",
                True,
                (
                    "Risk-control approval was confirmed."
                    if passed
                    else "Risk-control approval was not confirmed."
                ),
                {"reported_status": status, "approved": approved},
            )
        ]

    def analyze(
        self,
        *,
        component_statuses: Mapping[str, Any],
        data_sources: list[Mapping[str, Any]],
        prediction_evidence: Mapping[str, Any] | None,
        pipeline_result: Any,
        risk_control_result: Any,
        as_of: datetime | str | None = None,
        additional_warnings: list[str] | None = None,
    ) -> SystemHealthReadinessResult:
        if not isinstance(component_statuses, Mapping):
            raise SystemHealthReadinessError(
                "component_statuses must be a mapping."
            )

        if not isinstance(data_sources, list):
            raise SystemHealthReadinessError(
                "data_sources must be a list."
            )

        if additional_warnings is not None:
            if not isinstance(additional_warnings, list) or any(
                not isinstance(item, str) for item in additional_warnings
            ):
                raise SystemHealthReadinessError(
                    "additional_warnings must be a list of strings."
                )

        checked_at = (
            self._parse_datetime(as_of, "as_of")
            if as_of is not None
            else datetime.now(timezone.utc)
        )

        checks: list[SystemHealthCheck] = []

        checks.extend(self._check_components(component_statuses))
        checks.extend(self._check_data_sources(data_sources, checked_at))
        checks.extend(self._check_prediction_evidence(prediction_evidence))
        checks.extend(self._check_pipeline(pipeline_result))
        checks.extend(self._check_risk_controls(risk_control_result))

        passed = sum(check.status == "PASS" for check in checks)
        warned = sum(check.status == "WARN" for check in checks)
        failed = sum(check.status == "FAIL" for check in checks)
        critical_failures = sum(
            check.status == "FAIL" and check.critical
            for check in checks
        )

        blocking_reasons = [
            check.message
            for check in checks
            if check.status == "FAIL" and check.critical
        ]

        warnings = [
            check.message
            for check in checks
            if check.status == "WARN"
        ]

        warnings.extend(additional_warnings or [])

        if critical_failures > 0:
            readiness_status = "NOT_READY"
            ready = False
            summary = (
                "System is not ready. One or more critical readiness "
                "requirements failed."
            )
        elif warned > 0 or warnings:
            readiness_status = "DEGRADED"
            ready = False
            summary = (
                "Critical checks passed, but warnings remain. "
                "Review the warnings before relying on the system."
            )
        else:
            readiness_status = "READY"
            ready = True
            summary = (
                "All supplied critical readiness checks passed. "
                "This is an operational readiness result, not proof "
                "of profitable predictions."
            )

        return SystemHealthReadinessResult(
            readiness_status=readiness_status,
            ready=ready,
            checked_at=checked_at.isoformat(),
            total_checks=len(checks),
            passed_checks=passed,
            warning_checks=warned,
            failed_checks=failed,
            critical_failures=critical_failures,
            checks=checks,
            blocking_reasons=blocking_reasons,
            warnings=warnings,
            summary=summary,
        )
