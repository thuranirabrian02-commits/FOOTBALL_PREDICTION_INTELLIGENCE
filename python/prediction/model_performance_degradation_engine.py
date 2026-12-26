
"""Detect deterioration in out-of-sample prediction performance.

Compares baseline and current binary prediction observations grouped by
model, market, and outcome. A degradation warning is evidence for review,
not proof that a model is permanently unsuitable.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log
from typing import Any


class ModelPerformanceDegradationError(ValueError):
    """Raised when performance observations or configuration are invalid."""


@dataclass(frozen=True)
class PredictionPerformanceObservation:
    model_name: str
    market: str
    outcome: str
    predicted_probability: float
    actual_result: bool | int | float


@dataclass(frozen=True)
class ModelPerformanceMetrics:
    prediction_count: int
    brier_score: float
    log_loss: float
    accuracy: float


@dataclass(frozen=True)
class ModelPerformanceDegradationResult:
    model_name: str
    market: str
    outcome: str
    baseline_metrics: ModelPerformanceMetrics | None
    current_metrics: ModelPerformanceMetrics | None
    brier_score_increase: float | None
    log_loss_increase: float | None
    accuracy_drop: float | None
    degradation_status: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ModelPerformanceDegradationSummary:
    results: tuple[ModelPerformanceDegradationResult, ...]
    comparison_count: int
    stable_count: int
    warning_count: int
    high_degradation_count: int
    insufficient_count: int
    overall_status: str
    warnings: tuple[str, ...]


class ModelPerformanceDegradationEngine:
    """Compare baseline and current prediction performance."""

    def __init__(
        self,
        *,
        minimum_baseline_predictions: int = 30,
        minimum_current_predictions: int = 10,
        warning_brier_increase: float = 0.02,
        high_brier_increase: float = 0.05,
        warning_log_loss_increase: float = 0.05,
        high_log_loss_increase: float = 0.10,
        warning_accuracy_drop: float = 0.05,
        high_accuracy_drop: float = 0.10,
        probability_epsilon: float = 1e-6,
    ) -> None:
        if (
            isinstance(minimum_baseline_predictions, bool)
            or not isinstance(minimum_baseline_predictions, int)
            or minimum_baseline_predictions < 1
        ):
            raise ModelPerformanceDegradationError(
                "minimum_baseline_predictions must be a positive integer."
            )

        if (
            isinstance(minimum_current_predictions, bool)
            or not isinstance(minimum_current_predictions, int)
            or minimum_current_predictions < 1
        ):
            raise ModelPerformanceDegradationError(
                "minimum_current_predictions must be a positive integer."
            )

        threshold_pairs = (
            (warning_brier_increase, high_brier_increase, "Brier"),
            (warning_log_loss_increase, high_log_loss_increase, "log-loss"),
            (warning_accuracy_drop, high_accuracy_drop, "accuracy"),
        )

        for warning, high, label in threshold_pairs:
            if (
                isinstance(warning, bool)
                or isinstance(high, bool)
                or not isinstance(warning, (int, float))
                or not isinstance(high, (int, float))
                or not isfinite(float(warning))
                or not isfinite(float(high))
                or warning < 0
                or high <= warning
            ):
                raise ModelPerformanceDegradationError(
                    f"{label} thresholds must be finite, non-negative, "
                    "and high must be greater than warning."
                )

        if (
            isinstance(probability_epsilon, bool)
            or not isinstance(probability_epsilon, (int, float))
            or not isfinite(float(probability_epsilon))
            or not 0 < probability_epsilon < 0.5
        ):
            raise ModelPerformanceDegradationError(
                "probability_epsilon must be between 0 and 0.5."
            )

        self.minimum_baseline_predictions = minimum_baseline_predictions
        self.minimum_current_predictions = minimum_current_predictions
        self.warning_brier_increase = float(warning_brier_increase)
        self.high_brier_increase = float(high_brier_increase)
        self.warning_log_loss_increase = float(warning_log_loss_increase)
        self.high_log_loss_increase = float(high_log_loss_increase)
        self.warning_accuracy_drop = float(warning_accuracy_drop)
        self.high_accuracy_drop = float(high_accuracy_drop)
        self.probability_epsilon = float(probability_epsilon)

    @staticmethod
    def _read(record: Any, field: str) -> Any:
        if isinstance(record, dict):
            return record.get(field)
        return getattr(record, field, None)

    @staticmethod
    def _validate_text(value: Any, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ModelPerformanceDegradationError(
                f"{field} must be a non-empty string."
            )
        return value.strip()

    @staticmethod
    def _validate_probability(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ModelPerformanceDegradationError(
                "predicted_probability must be numeric."
            )

        probability = float(value)
        if not isfinite(probability) or not 0 <= probability <= 1:
            raise ModelPerformanceDegradationError(
                "predicted_probability must be finite and between 0 and 1."
            )
        return probability

    @staticmethod
    def _validate_actual_result(value: Any) -> int:
        if isinstance(value, bool):
            return int(value)

        if (
            isinstance(value, (int, float))
            and isfinite(float(value))
            and float(value) in (0.0, 1.0)
        ):
            return int(value)

        raise ModelPerformanceDegradationError(
            "actual_result must be boolean or numeric 0/1."
        )

    def _normalise(self, records: list[Any]) -> dict[
        tuple[str, str, str], list[tuple[float, int]]
    ]:
        if not isinstance(records, list):
            raise ModelPerformanceDegradationError(
                "Prediction observations must be supplied as a list."
            )

        grouped: dict[
            tuple[str, str, str], list[tuple[float, int]]
        ] = {}

        for record in records:
            model_name = self._validate_text(
                self._read(record, "model_name"), "model_name"
            )
            market = self._validate_text(
                self._read(record, "market"), "market"
            )
            outcome = self._validate_text(
                self._read(record, "outcome"), "outcome"
            )
            probability = self._validate_probability(
                self._read(record, "predicted_probability")
            )
            actual = self._validate_actual_result(
                self._read(record, "actual_result")
            )

            key = (model_name, market, outcome)
            grouped.setdefault(key, []).append((probability, actual))

        return grouped

    def _metrics(
        self, observations: list[tuple[float, int]]
    ) -> ModelPerformanceMetrics:
        count = len(observations)
        brier_total = 0.0
        log_loss_total = 0.0
        correct = 0

        for probability, actual in observations:
            error = probability - actual
            brier_total += error * error

            clipped = min(
                max(probability, self.probability_epsilon),
                1.0 - self.probability_epsilon,
            )
            log_loss_total -= (
                actual * log(clipped)
                + (1 - actual) * log(1.0 - clipped)
            )

            predicted_class = int(probability >= 0.5)
            correct += int(predicted_class == actual)

        return ModelPerformanceMetrics(
            prediction_count=count,
            brier_score=brier_total / count,
            log_loss=log_loss_total / count,
            accuracy=correct / count,
        )

    def analyze(
        self,
        baseline_predictions: list[Any],
        current_predictions: list[Any],
    ) -> ModelPerformanceDegradationSummary:
        baseline = self._normalise(baseline_predictions)
        current = self._normalise(current_predictions)

        all_keys = sorted(set(baseline) | set(current))
        results: list[ModelPerformanceDegradationResult] = []

        for model_name, market, outcome in all_keys:
            key = (model_name, market, outcome)
            baseline_observations = baseline.get(key, [])
            current_observations = current.get(key, [])

            baseline_metrics = (
                self._metrics(baseline_observations)
                if baseline_observations else None
            )
            current_metrics = (
                self._metrics(current_observations)
                if current_observations else None
            )

            reasons: list[str] = []

            if (
                baseline_metrics is None
                or current_metrics is None
                or baseline_metrics.prediction_count
                < self.minimum_baseline_predictions
                or current_metrics.prediction_count
                < self.minimum_current_predictions
            ):
                if baseline_metrics is None:
                    reasons.append("Baseline observations are missing.")
                elif (
                    baseline_metrics.prediction_count
                    < self.minimum_baseline_predictions
                ):
                    reasons.append("Baseline sample is below the minimum.")

                if current_metrics is None:
                    reasons.append("Current observations are missing.")
                elif (
                    current_metrics.prediction_count
                    < self.minimum_current_predictions
                ):
                    reasons.append("Current sample is below the minimum.")

                results.append(
                    ModelPerformanceDegradationResult(
                        model_name=model_name,
                        market=market,
                        outcome=outcome,
                        baseline_metrics=baseline_metrics,
                        current_metrics=current_metrics,
                        brier_score_increase=None,
                        log_loss_increase=None,
                        accuracy_drop=None,
                        degradation_status="INSUFFICIENT_DATA",
                        reasons=tuple(reasons),
                    )
                )
                continue

            brier_increase = (
                current_metrics.brier_score - baseline_metrics.brier_score
            )
            log_loss_increase = (
                current_metrics.log_loss - baseline_metrics.log_loss
            )
            accuracy_drop = (
                baseline_metrics.accuracy - current_metrics.accuracy
            )

            high = (
                brier_increase >= self.high_brier_increase
                or log_loss_increase >= self.high_log_loss_increase
                or accuracy_drop >= self.high_accuracy_drop
            )
            warning = (
                brier_increase >= self.warning_brier_increase
                or log_loss_increase >= self.warning_log_loss_increase
                or accuracy_drop >= self.warning_accuracy_drop
            )

            if high:
                status = "HIGH_DEGRADATION"
                reasons.append(
                    "One or more performance metrics crossed a high "
                    "degradation threshold."
                )
            elif warning:
                status = "WARNING"
                reasons.append(
                    "One or more performance metrics crossed a warning "
                    "degradation threshold."
                )
            else:
                status = "STABLE"
                reasons.append(
                    "No configured performance degradation threshold "
                    "was crossed."
                )

            results.append(
                ModelPerformanceDegradationResult(
                    model_name=model_name,
                    market=market,
                    outcome=outcome,
                    baseline_metrics=baseline_metrics,
                    current_metrics=current_metrics,
                    brier_score_increase=brier_increase,
                    log_loss_increase=log_loss_increase,
                    accuracy_drop=accuracy_drop,
                    degradation_status=status,
                    reasons=tuple(reasons),
                )
            )

        stable_count = sum(
            item.degradation_status == "STABLE" for item in results
        )
        warning_count = sum(
            item.degradation_status == "WARNING" for item in results
        )
        high_count = sum(
            item.degradation_status == "HIGH_DEGRADATION"
            for item in results
        )
        insufficient_count = sum(
            item.degradation_status == "INSUFFICIENT_DATA"
            for item in results
        )

        if high_count:
            overall_status = "HIGH_DEGRADATION"
        elif warning_count:
            overall_status = "WARNING"
        elif insufficient_count and not stable_count:
            overall_status = "INSUFFICIENT_DATA"
        elif insufficient_count:
            overall_status = "PARTIALLY_EVALUATED"
        elif results:
            overall_status = "STABLE"
        else:
            overall_status = "NO_COMPARISONS"

        warnings: list[str] = []
        if insufficient_count:
            warnings.append(
                f"{insufficient_count} comparison group(s) had "
                "insufficient observations."
            )
        if high_count or warning_count:
            warnings.append(
                "Performance changes should be reviewed using "
                "chronological out-of-sample data."
            )

        return ModelPerformanceDegradationSummary(
            results=tuple(results),
            comparison_count=len(results),
            stable_count=stable_count,
            warning_count=warning_count,
            high_degradation_count=high_count,
            insufficient_count=insufficient_count,
            overall_status=overall_status,
            warnings=tuple(warnings),
        )
