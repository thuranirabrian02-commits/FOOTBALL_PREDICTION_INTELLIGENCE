
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime
from typing import Any, Callable, Iterable


class DailyPredictionPipelineIntegrationError(ValueError):
    """Raised when daily pipeline integration inputs are invalid."""


@dataclass
class FixturePipelineRun:
    fixture_id: str
    fixture: Any
    analysis_result: Any = None
    pipeline_result: Any = None
    status: str = "PENDING"
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "status": self.status,
            "warnings": list(self.warnings),
            "error": self.error,
        }


@dataclass
class DailyPredictionPipelineResult:
    target_date: str
    orchestration_result: Any
    fixture_runs: list[FixturePipelineRun]
    portfolio_result: Any = None
    stake_result: Any = None
    risk_control_result: Any = None
    final_decision_result: Any = None
    report_result: Any = None
    discovered_count: int = 0
    processed_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    qualified_fixture_count: int = 0
    status: str = "REVIEW_REQUIRED"
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "target_date": self.target_date,
            "discovered_count": self.discovered_count,
            "processed_count": self.processed_count,
            "failed_count": self.failed_count,
            "skipped_count": self.skipped_count,
            "qualified_fixture_count": self.qualified_fixture_count,
            "status": self.status,
            "fixture_runs": [
                run.summary() for run in self.fixture_runs
            ],
            "warnings": list(self.warnings),
        }


class DailyPredictionPipelineIntegrationEngine:
    """
    Coordinates the existing daily football analysis engines.

    The orchestration engine handles discovery, freshness and
    prioritisation. The fixture callback connects the existing
    per-fixture analysis, prediction, derived-market, odds and
    opportunity engines.

    Optional callbacks connect portfolio, stake, risk and final
    decision stages.

    This engine does not download data, place bets, invent missing
    probabilities, or assume accumulator independence.
    """

    def __init__(
        self,
        *,
        orchestration_engine: Any,
        fixture_analysis_callback: Callable[[Any], Any],
        fixture_pipeline_callback: Callable[[Any, Any], Any],
        portfolio_callback: Callable[[list[Any]], Any] | None = None,
        stake_callback: Callable[[Any, list[Any]], Any] | None = None,
        risk_control_callback: Callable[[Any, Any], Any] | None = None,
        decision_callback: Callable[[Any, Any, Any], Any] | None = None,
        report_engine: Any | None = None,
        continue_on_fixture_error: bool = True,
    ) -> None:
        self._require_callable(
            orchestration_engine,
            "analyze",
            "orchestration_engine",
        )

        if not callable(fixture_analysis_callback):
            raise DailyPredictionPipelineIntegrationError(
                "fixture_analysis_callback must be callable."
            )

        if not callable(fixture_pipeline_callback):
            raise DailyPredictionPipelineIntegrationError(
                "fixture_pipeline_callback must be callable."
            )

        for callback_name, callback in (
            ("portfolio_callback", portfolio_callback),
            ("stake_callback", stake_callback),
            ("risk_control_callback", risk_control_callback),
            ("decision_callback", decision_callback),
        ):
            if callback is not None and not callable(callback):
                raise DailyPredictionPipelineIntegrationError(
                    f"{callback_name} must be callable or None."
                )

        if report_engine is not None:
            self._require_callable(
                report_engine,
                "analyze",
                "report_engine",
            )

        if not isinstance(continue_on_fixture_error, bool):
            raise DailyPredictionPipelineIntegrationError(
                "continue_on_fixture_error must be boolean."
            )

        self.orchestration_engine = orchestration_engine
        self.fixture_analysis_callback = fixture_analysis_callback
        self.fixture_pipeline_callback = fixture_pipeline_callback
        self.portfolio_callback = portfolio_callback
        self.stake_callback = stake_callback
        self.risk_control_callback = risk_control_callback
        self.decision_callback = decision_callback
        self.report_engine = report_engine
        self.continue_on_fixture_error = continue_on_fixture_error

    @staticmethod
    def _require_callable(
        instance: Any,
        method_name: str,
        description: str,
    ) -> None:
        if instance is None or not callable(
            getattr(instance, method_name, None)
        ):
            raise DailyPredictionPipelineIntegrationError(
                f"{description} must provide a callable "
                f"{method_name}() method."
            )

    @staticmethod
    def _get(value: Any, name: str, default: Any = None) -> Any:
        if isinstance(value, dict):
            return value.get(name, default)
        return getattr(value, name, default)

    @staticmethod
    def _as_text(value: Any) -> str:
        if isinstance(value, datetime):
            return value.date().isoformat()
        if isinstance(value, date):
            return value.isoformat()
        text = str(value).strip()
        if not text:
            raise DailyPredictionPipelineIntegrationError(
                "target_date cannot be empty."
            )
        return text

    @staticmethod
    def _fixture_id(fixture: Any) -> str:
        value = (
            fixture.get("fixture_id")
            if isinstance(fixture, dict)
            else getattr(fixture, "fixture_id", None)
        )

        if value is None or not str(value).strip():
            raise DailyPredictionPipelineIntegrationError(
                "Every fixture must have a non-empty fixture_id."
            )

        return str(value).strip()

    @staticmethod
    def _warnings(value: Any) -> list[str]:
        warnings = (
            value.get("warnings", [])
            if isinstance(value, dict)
            else getattr(value, "warnings", [])
        )
        if not isinstance(warnings, (list, tuple)):
            return []
        return [str(item) for item in warnings]

    @staticmethod
    def _status(value: Any) -> str:
        status = (
            value.get("status")
            if isinstance(value, dict)
            else getattr(value, "status", None)
        )
        return str(status).upper() if status is not None else "UNKNOWN"

    @staticmethod
    def _count(value: Any, field_name: str) -> int:
        raw = (
            value.get(field_name, 0)
            if isinstance(value, dict)
            else getattr(value, field_name, 0)
        )
        try:
            result = int(raw)
        except (TypeError, ValueError):
            return 0
        return max(0, result)

    @staticmethod
    def _serializable(value: Any) -> Any:
        if value is None:
            return None
        if hasattr(value, "summary") and callable(value.summary):
            return value.summary()
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, dict):
            return value
        return value

    def _run_fixture_pipeline(
        self,
        fixture: Any,
        analysis_result: Any,
    ) -> Any:
        return self.fixture_pipeline_callback(
            fixture,
            analysis_result,
        )

    def _run_optional_stage(
        self,
        stage_name: str,
        callback: Callable[..., Any] | None,
        *args: Any,
        warnings: list[str],
    ) -> Any:
        if callback is None:
            warnings.append(
                f"{stage_name} was not executed because its "
                "callback was not configured."
            )
            return None

        try:
            return callback(*args)
        except Exception as exc:
            warnings.append(
                f"{stage_name} failed: {type(exc).__name__}: {exc}"
            )
            return None

    def analyze(
        self,
        fixtures: Iterable[Any],
        freshness_records: Iterable[Any],
        priority_candidates: Iterable[Any],
        *,
        target_date: date | str,
        as_of: datetime,
        bankroll: float | None = None,
        existing_daily_exposure: float = 0.0,
        additional_warnings: list[str] | None = None,
    ) -> DailyPredictionPipelineResult:
        """
        Run the daily pipeline.

        fixture_analysis_callback:
            Receives one discovered fixture and returns its analysis.

        fixture_pipeline_callback:
            Receives (fixture, analysis_result). It should connect the
            existing prediction, derived-market, odds/value and
            opportunity-screening engines for that fixture.

        portfolio_callback:
            Receives the successful per-fixture pipeline results.

        stake_callback:
            Receives (portfolio_result, successful_fixture_results).

        risk_control_callback:
            Receives (stake_result, portfolio_result).

        decision_callback:
            Receives (risk_control_result, portfolio_result, stake_result).
        """
        if not isinstance(as_of, datetime):
            raise DailyPredictionPipelineIntegrationError(
                "as_of must be a datetime."
            )

        if not isinstance(existing_daily_exposure, (int, float)):
            raise DailyPredictionPipelineIntegrationError(
                "existing_daily_exposure must be numeric."
            )

        if existing_daily_exposure < 0:
            raise DailyPredictionPipelineIntegrationError(
                "existing_daily_exposure cannot be negative."
            )

        if bankroll is not None:
            if (
                isinstance(bankroll, bool)
                or not isinstance(bankroll, (int, float))
                or bankroll <= 0
            ):
                raise DailyPredictionPipelineIntegrationError(
                    "bankroll must be a positive number or None."
                )

        target_date_text = self._as_text(target_date)
        warnings = list(additional_warnings or [])

        fixture_list = list(fixtures)
        freshness_list = list(freshness_records)
        candidate_list = list(priority_candidates)

        # Validate IDs before the orchestration engine receives them.
        for fixture in fixture_list:
            self._fixture_id(fixture)

        fixture_results_by_id: dict[str, FixturePipelineRun] = {}

        def analysis_callback(fixture: Any) -> Any:
            fixture_id = self._fixture_id(fixture)
            result = self.fixture_analysis_callback(fixture)

            fixture_results_by_id[fixture_id] = FixturePipelineRun(
                fixture_id=fixture_id,
                fixture=fixture,
                analysis_result=result,
                status="ANALYSED",
                warnings=self._warnings(result),
            )
            return result

        def prediction_callback(
            fixture: Any,
            analysis_result: Any,
        ) -> Any:
            fixture_id = self._fixture_id(fixture)
            run = fixture_results_by_id.get(fixture_id)

            if run is None:
                run = FixturePipelineRun(
                    fixture_id=fixture_id,
                    fixture=fixture,
                    analysis_result=analysis_result,
                    status="ANALYSED",
                )
                fixture_results_by_id[fixture_id] = run

            result = self._run_fixture_pipeline(
                fixture,
                analysis_result,
            )

            run.pipeline_result = result
            run.warnings.extend(self._warnings(result))

            result_status = self._status(result)

            if result_status in {
                "FAILED",
                "ERROR",
                "REJECTED",
                "BLOCKED",
            }:
                run.status = result_status
            else:
                run.status = "PROCESSED"

            return result

        # Engine 054 requires both callbacks or neither.
        orchestration_result = self.orchestration_engine.analyze(
            fixture_list,
            freshness_list,
            candidate_list,
            target_date=target_date,
            as_of=as_of,
            fixture_analysis_callback=analysis_callback,
            prediction_callback=prediction_callback,
        )

        warnings.extend(self._warnings(orchestration_result))

        orchestration_runs = self._get(
            orchestration_result,
            "fixture_runs",
            [],
        )

        # Preserve failed/skipped runs reported by Engine 054.
        if isinstance(orchestration_runs, (list, tuple)):
            for orchestration_run in orchestration_runs:
                fixture = self._get(orchestration_run, "fixture")
                fixture_id_value = self._get(
                    orchestration_run,
                    "fixture_id",
                )

                if fixture_id_value is None and fixture is not None:
                    fixture_id_value = self._fixture_id(fixture)

                if fixture_id_value is None:
                    continue

                fixture_id = str(fixture_id_value)
                existing = fixture_results_by_id.get(fixture_id)

                if existing is None:
                    fixture_results_by_id[fixture_id] = FixturePipelineRun(
                        fixture_id=fixture_id,
                        fixture=fixture,
                        analysis_result=self._get(
                            orchestration_run,
                            "analysis_result",
                        ),
                        pipeline_result=self._get(
                            orchestration_run,
                            "prediction_result",
                        ),
                        status=str(
                            self._get(
                                orchestration_run,
                                "status",
                                "SKIPPED",
                            )
                        ).upper(),
                        warnings=self._warnings(orchestration_run),
                        error=self._get(orchestration_run, "error"),
                    )
                elif self._get(orchestration_run, "error"):
                    existing.error = str(
                        self._get(orchestration_run, "error")
                    )
                    existing.status = "FAILED"

        fixture_runs = list(fixture_results_by_id.values())

        successful_runs = [
            run
            for run in fixture_runs
            if run.pipeline_result is not None
            and run.status == "PROCESSED"
        ]

        successful_results = [
            run.pipeline_result for run in successful_runs
        ]

        # Portfolio selection is a separate stage. No portfolio is
        # fabricated when no callback is configured.
        portfolio_result = self._run_optional_stage(
            "Portfolio selection",
            self.portfolio_callback,
            successful_results,
            warnings=warnings,
        )

        stake_result = None
        if self.stake_callback is not None:
            if portfolio_result is not None:
                stake_result = self._run_optional_stage(
                    "Stake management",
                    self.stake_callback,
                    portfolio_result,
                    successful_results,
                    warnings=warnings,
                )
            else:
                warnings.append(
                    "Stake management skipped because no portfolio "
                    "result was available."
                )
        else:
            warnings.append(
                "Stake management was not executed because its "
                "callback was not configured."
            )

        risk_control_result = None
        if self.risk_control_callback is not None:
            if stake_result is not None:
                risk_control_result = self._run_optional_stage(
                    "Risk control",
                    self.risk_control_callback,
                    stake_result,
                    portfolio_result,
                    warnings=warnings,
                )
            else:
                warnings.append(
                    "Risk control skipped because no stake result "
                    "was available."
                )
        else:
            warnings.append(
                "Risk control was not executed because its "
                "callback was not configured."
            )

        final_decision_result = None
        if self.decision_callback is not None:
            if risk_control_result is not None:
                final_decision_result = self._run_optional_stage(
                    "Final betting decision",
                    self.decision_callback,
                    risk_control_result,
                    portfolio_result,
                    stake_result,
                    warnings=warnings,
                )
            else:
                warnings.append(
                    "Final decision skipped because no risk-control "
                    "result was available."
                )
        else:
            warnings.append(
                "Final betting decision was not executed because "
                "its callback was not configured."
            )

        report_result = None
        if self.report_engine is not None:
            report_result = self._run_optional_stage(
                "Daily report generation",
                self.report_engine.analyze,
                target_date=target_date_text,
                orchestration_result=orchestration_result,
                prediction_result=successful_results,
                portfolio_result=portfolio_result,
                risk_control_result=risk_control_result,
                final_decision_result=final_decision_result,
                additional_warnings=warnings,
            ) if False else None

            # Keep keyword arguments explicit for the report engine.
            try:
                report_result = self.report_engine.analyze(
                    target_date=target_date_text,
                    orchestration_result=orchestration_result,
                    prediction_result=successful_results,
                    portfolio_result=portfolio_result,
                    risk_control_result=risk_control_result,
                    final_decision_result=final_decision_result,
                    additional_warnings=warnings,
                )
            except Exception as exc:
                warnings.append(
                    "Daily report generation failed: "
                    f"{type(exc).__name__}: {exc}"
                )
        else:
            warnings.append(
                "Daily report was not generated because no report "
                "engine was configured."
            )

        failed_count = sum(
            1 for run in fixture_runs
            if run.status in {"FAILED", "ERROR", "REJECTED", "BLOCKED"}
        )

        processed_count = len(successful_runs)

        skipped_count = max(
            0,
            self._count(orchestration_result, "skipped_count"),
        )

        discovered_count = self._count(
            orchestration_result,
            "discovered_count",
        )

        qualified_fixture_count = sum(
            1
            for result in successful_results
            if self._status(result) in {
                "QUALIFIED",
                "APPROVED",
                "READY",
            }
        )

        final_status = self._status(final_decision_result)

        if final_decision_result is None:
            status = "REVIEW_REQUIRED"
        elif final_status == "NO_BET":
            status = "NO_BET"
        elif final_status in {"APPROVED", "APPROVED_WITH_EXCLUSIONS"}:
            status = "DECISIONS_APPROVED"
        else:
            status = "REVIEW_REQUIRED"

        if failed_count:
            warnings.append(
                f"{failed_count} fixture pipeline run(s) failed "
                "or were blocked."
            )

        if processed_count == 0 and discovered_count > 0:
            warnings.append(
                "No fixtures completed the per-fixture pipeline."
            )

        return DailyPredictionPipelineResult(
            target_date=target_date_text,
            orchestration_result=orchestration_result,
            fixture_runs=fixture_runs,
            portfolio_result=portfolio_result,
            stake_result=stake_result,
            risk_control_result=risk_control_result,
            final_decision_result=final_decision_result,
            report_result=report_result,
            discovered_count=discovered_count,
            processed_count=processed_count,
            failed_count=failed_count,
            skipped_count=skipped_count,
            qualified_fixture_count=qualified_fixture_count,
            status=status,
            warnings=warnings,
        )
