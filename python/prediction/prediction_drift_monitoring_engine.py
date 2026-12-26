
"""Prediction drift monitoring engine.

Compares current prediction probability distributions with a historical
baseline. It detects changes in model outputs but does not determine
whether those changes represent lower predictive accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any


class PredictionDriftMonitoringError(ValueError):
    """Raised when prediction drift input is invalid."""


@dataclass(frozen=True)
class PredictionDriftResult:
    model_name: str
    market: str
    outcome: str
    baseline_count: int
    current_count: int
    baseline_mean_probability: float | None
    current_mean_probability: float | None
    mean_probability_shift: float | None
    mean_absolute_shift: float | None
    baseline_standard_deviation: float | None
    current_standard_deviation: float | None
    population_stability_index: float | None
    drift_status: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class PredictionDriftSummary:
    results: tuple[PredictionDriftResult, ...]
    comparison_count: int
    stable_count: int
    warning_count: int
    high_drift_count: int
    insufficient_count: int
    average_absolute_shift: float | None
    overall_status: str
    warnings: tuple[str, ...]


class PredictionDriftMonitoringEngine:
    """Monitor changes in historical and current model probabilities."""

    STATUSES = {
        "STABLE",
        "WARNING",
        "HIGH_DRIFT",
        "INSUFFICIENT_DATA",
    }

    def __init__(
        self,
        *,
        minimum_baseline_predictions: int = 30,
        minimum_current_predictions: int = 10,
        warning_mean_shift: float = 0.05,
        high_mean_shift: float = 0.10,
        warning_psi: float = 0.10,
        high_psi: float = 0.25,
        number_of_bins: int = 10,
        probability_epsilon: float = 1e-6,
    ):
        if (
            not isinstance(minimum_baseline_predictions, int)
            or isinstance(minimum_baseline_predictions, bool)
            or minimum_baseline_predictions < 2
        ):
            raise PredictionDriftMonitoringError(
                "minimum_baseline_predictions must be an integer >= 2."
            )

        if (
            not isinstance(minimum_current_predictions, int)
            or isinstance(minimum_current_predictions, bool)
            or minimum_current_predictions < 2
        ):
            raise PredictionDriftMonitoringError(
                "minimum_current_predictions must be an integer >= 2."
            )

        for name, value in (
            ("warning_mean_shift", warning_mean_shift),
            ("high_mean_shift", high_mean_shift),
            ("warning_psi", warning_psi),
            ("high_psi", high_psi),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not isfinite(float(value))
                or value < 0
            ):
                raise PredictionDriftMonitoringError(
                    f"{name} must be finite and non-negative."
                )

        if warning_mean_shift > high_mean_shift:
            raise PredictionDriftMonitoringError(
                "warning_mean_shift cannot exceed high_mean_shift."
            )

        if warning_psi > high_psi:
            raise PredictionDriftMonitoringError(
                "warning_psi cannot exceed high_psi."
            )

        if (
            not isinstance(number_of_bins, int)
            or isinstance(number_of_bins, bool)
            or number_of_bins < 2
        ):
            raise PredictionDriftMonitoringError(
                "number_of_bins must be an integer >= 2."
            )

        if (
            not isinstance(probability_epsilon, (int, float))
            or isinstance(probability_epsilon, bool)
            or not isfinite(float(probability_epsilon))
            or not 0 < probability_epsilon < 0.5
        ):
            raise PredictionDriftMonitoringError(
                "probability_epsilon must be between 0 and 0.5."
            )

        self.minimum_baseline_predictions = minimum_baseline_predictions
        self.minimum_current_predictions = minimum_current_predictions
        self.warning_mean_shift = float(warning_mean_shift)
        self.high_mean_shift = float(high_mean_shift)
        self.warning_psi = float(warning_psi)
        self.high_psi = float(high_psi)
        self.number_of_bins = number_of_bins
        self.probability_epsilon = float(probability_epsilon)

    @staticmethod
    def _read(item: Any, name: str, default: Any = None) -> Any:
        if isinstance(item, dict):
            return item.get(name, default)
        return getattr(item, name, default)

    @staticmethod
    def _validate_text(value: Any, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PredictionDriftMonitoringError(
                f"{field} must be a non-empty string."
            )
        return value.strip()

    @staticmethod
    def _validate_probability(value: Any, field: str) -> float:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not isfinite(float(value))
            or not 0 <= value <= 1
        ):
            raise PredictionDriftMonitoringError(
                f"{field} must be a finite probability between 0 and 1."
            )
        return float(value)

    def _normalise_records(
        self,
        records: list[Any],
        period: str,
    ) -> dict[tuple[str, str, str], list[float]]:
        grouped: dict[tuple[str, str, str], list[float]] = {}

        for index, record in enumerate(records):
            model = self._validate_text(
                self._read(record, "model_name"),
                f"{period}[{index}].model_name",
            )
            market = self._validate_text(
                self._read(record, "market"),
                f"{period}[{index}].market",
            )
            outcome = self._validate_text(
                self._read(record, "outcome"),
                f"{period}[{index}].outcome",
            )
            probability = self._validate_probability(
                self._read(record, "probability"),
                f"{period}[{index}].probability",
            )

            key = (model, market, outcome)
            grouped.setdefault(key, []).append(probability)

        return grouped

    @staticmethod
    def _mean(values: list[float]) -> float:
        return sum(values) / len(values)

    @staticmethod
    def _standard_deviation(values: list[float]) -> float:
        if len(values) < 2:
            return 0.0

        mean = sum(values) / len(values)
        variance = sum(
            (value - mean) ** 2 for value in values
        ) / len(values)

        return variance ** 0.5

    def _calculate_psi(
        self,
        baseline: list[float],
        current: list[float],
    ) -> float:
        """Calculate PSI using equal-width probability bins."""

        bin_count = self.number_of_bins
        baseline_counts = [0] * bin_count
        current_counts = [0] * bin_count

        def get_bin(value: float) -> int:
            if value >= 1:
                return bin_count - 1
            return min(int(value * bin_count), bin_count - 1)

        for value in baseline:
            baseline_counts[get_bin(value)] += 1

        for value in current:
            current_counts[get_bin(value)] += 1

        baseline_total = len(baseline)
        current_total = len(current)
        psi = 0.0

        for baseline_count, current_count in zip(
            baseline_counts,
            current_counts,
        ):
            baseline_share = max(
                baseline_count / baseline_total,
                self.probability_epsilon,
            )
            current_share = max(
                current_count / current_total,
                self.probability_epsilon,
            )

            psi += (
                (current_share - baseline_share)
                * __import__("math").log(
                    current_share / baseline_share
                )
            )

        return psi

    def _analyse_group(
        self,
        key: tuple[str, str, str],
        baseline: list[float],
        current: list[float],
    ) -> PredictionDriftResult:
        model, market, outcome = key
        reasons = []

        if (
            len(baseline) < self.minimum_baseline_predictions
            or len(current) < self.minimum_current_predictions
        ):
            if len(baseline) < self.minimum_baseline_predictions:
                reasons.append("Historical baseline sample is insufficient.")

            if len(current) < self.minimum_current_predictions:
                reasons.append("Current prediction sample is insufficient.")

            return PredictionDriftResult(
                model_name=model,
                market=market,
                outcome=outcome,
                baseline_count=len(baseline),
                current_count=len(current),
                baseline_mean_probability=(
                    self._mean(baseline) if baseline else None
                ),
                current_mean_probability=(
                    self._mean(current) if current else None
                ),
                mean_probability_shift=None,
                mean_absolute_shift=None,
                baseline_standard_deviation=(
                    self._standard_deviation(baseline)
                    if baseline else None
                ),
                current_standard_deviation=(
                    self._standard_deviation(current)
                    if current else None
                ),
                population_stability_index=None,
                drift_status="INSUFFICIENT_DATA",
                reasons=tuple(reasons),
            )

        baseline_mean = self._mean(baseline)
        current_mean = self._mean(current)

        shift = current_mean - baseline_mean
        absolute_shift = abs(shift)

        psi = self._calculate_psi(baseline, current)

        reasons.append(
            f"Mean probability changed by {shift:.4f}."
        )
        reasons.append(
            f"Population stability index is {psi:.4f}."
        )

        if (
            absolute_shift >= self.high_mean_shift
            or psi >= self.high_psi
        ):
            status = "HIGH_DRIFT"
        elif (
            absolute_shift >= self.warning_mean_shift
            or psi >= self.warning_psi
        ):
            status = "WARNING"
        else:
            status = "STABLE"

        return PredictionDriftResult(
            model_name=model,
            market=market,
            outcome=outcome,
            baseline_count=len(baseline),
            current_count=len(current),
            baseline_mean_probability=baseline_mean,
            current_mean_probability=current_mean,
            mean_probability_shift=shift,
            mean_absolute_shift=absolute_shift,
            baseline_standard_deviation=(
                self._standard_deviation(baseline)
            ),
            current_standard_deviation=(
                self._standard_deviation(current)
            ),
            population_stability_index=psi,
            drift_status=status,
            reasons=tuple(reasons),
        )

    def analyze(
        self,
        baseline_predictions: list[Any],
        current_predictions: list[Any],
    ) -> PredictionDriftSummary:
        if not isinstance(baseline_predictions, list):
            raise PredictionDriftMonitoringError(
                "baseline_predictions must be a list."
            )

        if not isinstance(current_predictions, list):
            raise PredictionDriftMonitoringError(
                "current_predictions must be a list."
            )

        baseline = self._normalise_records(
            baseline_predictions,
            "baseline_predictions",
        )
        current = self._normalise_records(
            current_predictions,
            "current_predictions",
        )

        keys = sorted(set(baseline) | set(current))

        results = tuple(
            self._analyse_group(
                key,
                baseline.get(key, []),
                current.get(key, []),
            )
            for key in keys
        )

        stable = sum(
            item.drift_status == "STABLE" for item in results
        )
        warning = sum(
            item.drift_status == "WARNING" for item in results
        )
        high = sum(
            item.drift_status == "HIGH_DRIFT" for item in results
        )
        insufficient = sum(
            item.drift_status == "INSUFFICIENT_DATA"
            for item in results
        )

        measurable_shifts = [
            item.mean_absolute_shift
            for item in results
            if item.mean_absolute_shift is not None
        ]

        average_shift = (
            sum(measurable_shifts) / len(measurable_shifts)
            if measurable_shifts else None
        )

        warnings = []

        if not results:
            warnings.append("No prediction records were supplied.")

        if insufficient:
            warnings.append(
                "Some model-market-outcome groups lack sufficient samples."
            )

        if high:
            overall_status = "HIGH_DRIFT"
        elif warning:
            overall_status = "WARNING"
        elif measurable_shifts:
            overall_status = "STABLE"
        else:
            overall_status = "INSUFFICIENT_DATA"

        return PredictionDriftSummary(
            results=results,
            comparison_count=len(results),
            stable_count=stable,
            warning_count=warning,
            high_drift_count=high,
            insufficient_count=insufficient,
            average_absolute_shift=average_shift,
            overall_status=overall_status,
            warnings=tuple(warnings),
        )
