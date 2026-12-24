
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

from .prediction_backtesting_engine import (
    PredictionBacktestResult,
    PredictionBacktestingEngine,
    PredictionBacktestingError,
)


class WalkForwardValidationError(Exception):
    """Raised when chronological walk-forward validation fails."""


@dataclass
class WalkForwardWindowResult:
    """Model evaluation results for one chronological window."""

    window_number: int
    start_date: date
    end_date: date
    model_results: dict[str, PredictionBacktestResult]
    warnings: list[str] = field(default_factory=list)


@dataclass
class MarketPerformanceTrend:
    """Change in a market's metrics from the first to last valid window."""

    model_name: str
    market: str
    first_window_start: date
    last_window_start: date
    first_sample_count: int
    last_sample_count: int
    accuracy_change: float
    brier_score_change: float
    log_loss_change: float
    expected_calibration_error_change: float


@dataclass
class WalkForwardValidationResult:
    """Complete chronological validation report."""

    model_names: list[str]
    first_fixture_date: date | None
    last_fixture_date: date | None
    window_days: int
    step_days: int
    minimum_samples: int
    windows: list[WalkForwardWindowResult]
    performance_trends: dict[str, MarketPerformanceTrend]
    warnings: list[str] = field(default_factory=list)


class WalkForwardValidationEngine:
    """
    Chronologically evaluate stored predictions in separate fixture windows.

    This engine evaluates existing settled predictions. It does not retrain
    models, refit calibration models, or generate new predictions.

    Windows are inclusive calendar-date ranges. By default, windows are
    non-overlapping 30-day periods.
    """

    def __init__(
        self,
        backtesting_engine: PredictionBacktestingEngine,
        window_days: int = 30,
        step_days: int | None = None,
        minimum_samples: int = 20,
    ) -> None:
        if backtesting_engine is None or not callable(
            getattr(backtesting_engine, "evaluate", None)
        ):
            raise WalkForwardValidationError(
                "backtesting_engine must provide evaluate()."
            )

        if (
            isinstance(window_days, bool)
            or not isinstance(window_days, int)
            or window_days < 1
        ):
            raise WalkForwardValidationError(
                "window_days must be a positive integer."
            )

        if step_days is None:
            step_days = window_days

        if (
            isinstance(step_days, bool)
            or not isinstance(step_days, int)
            or step_days < 1
        ):
            raise WalkForwardValidationError(
                "step_days must be a positive integer."
            )

        if (
            isinstance(minimum_samples, bool)
            or not isinstance(minimum_samples, int)
            or minimum_samples < 1
        ):
            raise WalkForwardValidationError(
                "minimum_samples must be a positive integer."
            )

        self.backtesting_engine = backtesting_engine
        self.history_engine = getattr(
            backtesting_engine,
            "history_engine",
            None,
        )

        if self.history_engine is None or not callable(
            getattr(self.history_engine, "get_predictions", None)
        ):
            raise WalkForwardValidationError(
                "The backtesting engine must expose a history_engine "
                "with get_predictions()."
            )

        self.window_days = window_days
        self.step_days = step_days
        self.minimum_samples = minimum_samples

    @staticmethod
    def _parse_fixture_date(value: Any) -> date | None:
        if isinstance(value, datetime):
            return value.date()

        if isinstance(value, date):
            return value

        if isinstance(value, str):
            try:
                return datetime.fromisoformat(
                    value.replace("Z", "+00:00")
                ).date()
            except ValueError:
                try:
                    return date.fromisoformat(value)
                except ValueError:
                    return None

        return None

    @staticmethod
    def _parse_optional_date(
        value: str | date | datetime | None,
        field_name: str,
    ) -> date | None:
        if value is None:
            return None

        parsed = WalkForwardValidationEngine._parse_fixture_date(
            value
        )

        if parsed is None:
            raise WalkForwardValidationError(
                f"{field_name} must be a valid ISO date or datetime."
            )

        return parsed

    @staticmethod
    def _window_datetime_bounds(
        start_date: date,
        end_date: date,
    ) -> tuple[datetime, datetime]:
        start = datetime.combine(
            start_date,
            time.min,
            tzinfo=timezone.utc,
        )

        end = datetime.combine(
            end_date,
            time.max,
            tzinfo=timezone.utc,
        )

        return start, end

    def _build_windows(
        self,
        first_date: date,
        last_date: date,
    ) -> list[tuple[date, date]]:
        windows: list[tuple[date, date]] = []
        current_start = first_date

        while current_start <= last_date:
            current_end = min(
                current_start + timedelta(days=self.window_days - 1),
                last_date,
            )

            windows.append((current_start, current_end))
            current_start += timedelta(days=self.step_days)

        return windows

    def _discover_models(
        self,
        records: list[dict[str, Any]],
        requested_models: list[str] | None,
    ) -> list[str]:
        if requested_models is not None:
            if (
                not isinstance(requested_models, list)
                or not requested_models
            ):
                raise WalkForwardValidationError(
                    "model_names must be a non-empty list when provided."
                )

            if any(
                not isinstance(name, str) or not name.strip()
                for name in requested_models
            ):
                raise WalkForwardValidationError(
                    "Every model name must be a non-empty string."
                )

            if len(set(requested_models)) != len(requested_models):
                raise WalkForwardValidationError(
                    "model_names cannot contain duplicates."
                )

            return sorted(requested_models)

        names = {
            record.get("model_name")
            for record in records
            if isinstance(record, dict)
            and isinstance(record.get("model_name"), str)
            and record["model_name"].strip()
        }

        return sorted(names)

    def _build_performance_trends(
        self,
        windows: list[WalkForwardWindowResult],
    ) -> dict[str, MarketPerformanceTrend]:
        trends: dict[str, MarketPerformanceTrend] = {}

        model_names = sorted({
            model_name
            for window in windows
            for model_name in window.model_results
        })

        for model_name in model_names:
            available_windows = [
                window
                for window in windows
                if model_name in window.model_results
            ]

            markets = sorted({
                market_name
                for window in available_windows
                for market_name in (
                    window.model_results[model_name].markets
                )
            })

            for market_name in markets:
                valid_windows = []

                for window in available_windows:
                    metrics = window.model_results[
                        model_name
                    ].markets.get(market_name)

                    if metrics is not None:
                        valid_windows.append((window, metrics))

                if len(valid_windows) < 2:
                    continue

                first_window, first_metrics = valid_windows[0]
                last_window, last_metrics = valid_windows[-1]

                key = f"{model_name}|{market_name}"

                trends[key] = MarketPerformanceTrend(
                    model_name=model_name,
                    market=market_name,
                    first_window_start=first_window.start_date,
                    last_window_start=last_window.start_date,
                    first_sample_count=first_metrics.sample_count,
                    last_sample_count=last_metrics.sample_count,
                    accuracy_change=(
                        last_metrics.accuracy
                        - first_metrics.accuracy
                    ),
                    brier_score_change=(
                        last_metrics.brier_score
                        - first_metrics.brier_score
                    ),
                    log_loss_change=(
                        last_metrics.log_loss
                        - first_metrics.log_loss
                    ),
                    expected_calibration_error_change=(
                        last_metrics.expected_calibration_error
                        - first_metrics.expected_calibration_error
                    ),
                )

        return trends

    def evaluate(
        self,
        model_names: list[str] | None = None,
        start_date: str | date | datetime | None = None,
        end_date: str | date | datetime | None = None,
        as_of_date: str | datetime | None = None,
        market: str | None = None,
    ) -> WalkForwardValidationResult:
        """
        Run chronological validation.

        start_date and end_date filter fixture dates.
        as_of_date filters prediction timestamps through Engine 027.
        market optionally restricts evaluation to one market.

        The as_of_date cutoff is not a fixture-date cutoff.
        """

        requested_start = self._parse_optional_date(
            start_date,
            "start_date",
        )

        requested_end = self._parse_optional_date(
            end_date,
            "end_date",
        )

        if (
            requested_start is not None
            and requested_end is not None
            and requested_start > requested_end
        ):
            raise WalkForwardValidationError(
                "start_date cannot be later than end_date."
            )

        if market is not None and (
            not isinstance(market, str) or not market.strip()
        ):
            raise WalkForwardValidationError(
                "market must be a non-empty string or None."
            )

        try:
            records = self.history_engine.get_predictions(
                settled_only=True,
            )
        except Exception as exc:
            raise WalkForwardValidationError(
                f"Could not retrieve prediction history: {exc}"
            ) from exc

        if not isinstance(records, list):
            raise WalkForwardValidationError(
                "get_predictions() must return a list."
            )

        warnings: list[str] = []
        valid_records: list[tuple[dict[str, Any], date]] = []

        for record in records:
            if not isinstance(record, dict):
                warnings.append(
                    "A non-dictionary prediction record was ignored."
                )
                continue

            if not isinstance(record.get("actual_outcome"), dict):
                continue

            fixture_day = self._parse_fixture_date(
                record.get("fixture_date")
            )

            if fixture_day is None:
                warnings.append(
                    "A settled prediction with an invalid fixture_date "
                    "was ignored."
                )
                continue

            if (
                requested_start is not None
                and fixture_day < requested_start
            ):
                continue

            if (
                requested_end is not None
                and fixture_day > requested_end
            ):
                continue

            valid_records.append((record, fixture_day))

        models = self._discover_models(
            [record for record, _ in valid_records],
            model_names,
        )

        if not valid_records:
            warnings.append(
                "No settled predictions with valid fixture dates "
                "were found in the requested date range."
            )

            return WalkForwardValidationResult(
                model_names=models,
                first_fixture_date=None,
                last_fixture_date=None,
                window_days=self.window_days,
                step_days=self.step_days,
                minimum_samples=self.minimum_samples,
                windows=[],
                performance_trends={},
                warnings=warnings,
            )

        available_models = {
            record.get("model_name")
            for record, _ in valid_records
        }

        for requested_model in models:
            if requested_model not in available_models:
                warnings.append(
                    f"No settled predictions were found for model "
                    f"'{requested_model}'."
                )

        first_fixture_date = min(
            fixture_day for _, fixture_day in valid_records
        )

        last_fixture_date = max(
            fixture_day for _, fixture_day in valid_records
        )

        date_windows = self._build_windows(
            first_fixture_date,
            last_fixture_date,
        )

        window_results: list[WalkForwardWindowResult] = []

        for index, (window_start, window_end) in enumerate(
            date_windows,
            start=1,
        ):
            window_warnings: list[str] = []

            # FIX: This must be a dictionary because model names are keys.
            model_results: dict[str, PredictionBacktestResult] = {}

            fixture_start_dt, fixture_end_dt = (
                self._window_datetime_bounds(
                    window_start,
                    window_end,
                )
            )

            for model_name in models:
                try:
                    result = self.backtesting_engine.evaluate(
                        model_name=model_name,
                        market=market,
                        fixture_start=fixture_start_dt,
                        fixture_end=fixture_end_dt,
                        as_of_date=as_of_date,
                    )

                except PredictionBacktestingError as exc:
                    window_warnings.append(
                        f"{model_name}: backtesting failed: {exc}"
                    )
                    continue

                except Exception as exc:
                    window_warnings.append(
                        f"{model_name}: unexpected evaluation error: {exc}"
                    )
                    continue

                model_results[model_name] = result

                if not result.markets:
                    window_warnings.append(
                        f"{model_name}: no valid market results in "
                        f"window {window_start} to {window_end}."
                    )

                for market_name, metrics in result.markets.items():
                    if metrics.sample_count < self.minimum_samples:
                        window_warnings.append(
                            f"{model_name}/{market_name}: only "
                            f"{metrics.sample_count} samples; minimum "
                            f"required is {self.minimum_samples}."
                        )

            window_results.append(
                WalkForwardWindowResult(
                    window_number=index,
                    start_date=window_start,
                    end_date=window_end,
                    model_results=model_results,
                    warnings=window_warnings,
                )
            )

        if not models:
            warnings.append(
                "No model names were available for validation."
            )

        performance_trends = self._build_performance_trends(
            window_results
        )

        return WalkForwardValidationResult(
            model_names=models,
            first_fixture_date=first_fixture_date,
            last_fixture_date=last_fixture_date,
            window_days=self.window_days,
            step_days=self.step_days,
            minimum_samples=self.minimum_samples,
            windows=window_results,
            performance_trends=performance_trends,
            warnings=warnings,
        )
