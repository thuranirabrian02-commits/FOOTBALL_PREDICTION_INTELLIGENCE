
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


class PredictionModelSelectionError(Exception):
    """Raised when prediction model comparison cannot be completed."""


@dataclass
class ModelMarketPerformance:
    """Aggregated performance of one model on one market."""

    model_name: str
    market: str
    sample_count: int
    window_count: int
    accuracy: float
    brier_score: float
    log_loss: float
    expected_calibration_error: float
    rank: int = 0


@dataclass
class MarketModelSelection:
    """Comparison and selection outcome for one market."""

    market: str
    selected_model: str | None
    candidates: list[ModelMarketPerformance]
    warnings: list[str] = field(default_factory=list)


@dataclass
class PredictionModelSelectionResult:
    """Complete model comparison and selection report."""

    selected_models: dict[str, str]
    market_results: dict[str, MarketModelSelection]
    minimum_samples: int
    minimum_windows: int
    warnings: list[str] = field(default_factory=list)


class PredictionModelSelectionEngine:
    """
    Compare models using chronological walk-forward backtest results.

    Metrics are aggregated using sample-count weighting. Model selection
    is performed independently for each market.

    This engine does not train models or generate predictions.
    """

    def __init__(
        self,
        minimum_samples: int = 20,
        minimum_windows: int = 2,
    ) -> None:
        if (
            isinstance(minimum_samples, bool)
            or not isinstance(minimum_samples, int)
            or minimum_samples < 1
        ):
            raise PredictionModelSelectionError(
                "minimum_samples must be a positive integer."
            )

        if (
            isinstance(minimum_windows, bool)
            or not isinstance(minimum_windows, int)
            or minimum_windows < 1
        ):
            raise PredictionModelSelectionError(
                "minimum_windows must be a positive integer."
            )

        self.minimum_samples = minimum_samples
        self.minimum_windows = minimum_windows

    @staticmethod
    def _finite_number(value: Any) -> bool:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )

    def _validate_metrics(
        self,
        metrics: Any,
    ) -> tuple[bool, str | None]:
        required = (
            "sample_count",
            "accuracy",
            "brier_score",
            "log_loss",
            "expected_calibration_error",
        )

        if metrics is None:
            return False, "Missing market metrics."

        for field_name in required:
            if not hasattr(metrics, field_name):
                return False, f"Missing metric field: {field_name}."

        sample_count = metrics.sample_count

        if (
            isinstance(sample_count, bool)
            or not isinstance(sample_count, int)
            or sample_count < 1
        ):
            return False, "sample_count must be a positive integer."

        accuracy = metrics.accuracy

        if (
            not self._finite_number(accuracy)
            or not 0 <= accuracy <= 1
        ):
            return False, "accuracy must be finite and between 0 and 1."

        for field_name in (
            "brier_score",
            "log_loss",
            "expected_calibration_error",
        ):
            value = getattr(metrics, field_name)

            if not self._finite_number(value) or value < 0:
                return False, f"{field_name} must be finite and non-negative."

        return True, None

    def _aggregate_model_market(
        self,
        model_name: str,
        market: str,
        window_metrics: list[Any],
    ) -> ModelMarketPerformance:
        total_samples = sum(
            metrics.sample_count for metrics in window_metrics
        )

        def weighted_average(field_name: str) -> float:
            weighted_total = sum(
                float(getattr(metrics, field_name))
                * metrics.sample_count
                for metrics in window_metrics
            )
            return weighted_total / total_samples

        return ModelMarketPerformance(
            model_name=model_name,
            market=market,
            sample_count=total_samples,
            window_count=len(window_metrics),
            accuracy=weighted_average("accuracy"),
            brier_score=weighted_average("brier_score"),
            log_loss=weighted_average("log_loss"),
            expected_calibration_error=weighted_average(
                "expected_calibration_error"
            ),
        )

    @staticmethod
    def _ranking_key(
        performance: ModelMarketPerformance,
    ) -> tuple[float, float, float, float, str]:
        return (
            performance.brier_score,
            performance.log_loss,
            performance.expected_calibration_error,
            -performance.accuracy,
            performance.model_name.casefold(),
        )

    def evaluate(
        self,
        walk_forward_result: Any,
    ) -> PredictionModelSelectionResult:
        """
        Compare models using a WalkForwardValidationResult.

        Models are selected separately for each market.

        A model is eligible only when it meets both minimum_samples
        and minimum_windows.
        """

        if walk_forward_result is None:
            raise PredictionModelSelectionError(
                "walk_forward_result cannot be None."
            )

        if not hasattr(walk_forward_result, "windows"):
            raise PredictionModelSelectionError(
                "walk_forward_result must provide windows."
            )

        windows = walk_forward_result.windows

        if not isinstance(windows, list):
            raise PredictionModelSelectionError(
                "walk_forward_result.windows must be a list."
            )

        warnings: list[str] = []

        source_warnings = getattr(
            walk_forward_result,
            "warnings",
            [],
        )

        if isinstance(source_warnings, list):
            warnings.extend(str(item) for item in source_warnings)

        if not windows:
            warnings.append(
                "No walk-forward windows were available for comparison."
            )

            return PredictionModelSelectionResult(
                selected_models={},
                market_results={},
                minimum_samples=self.minimum_samples,
                minimum_windows=self.minimum_windows,
                warnings=warnings,
            )

        # Collect metrics by model and market across chronological windows.
        collected: dict[str, dict[str, list[Any]]] = {}
        market_warnings: dict[str, list[str]] = {}

        for window_index, window in enumerate(windows, start=1):
            if not hasattr(window, "model_results"):
                warnings.append(
                    f"Window {window_index} has no model_results field."
                )
                continue

            model_results = window.model_results

            if not isinstance(model_results, dict):
                warnings.append(
                    f"Window {window_index} model_results must be a dictionary."
                )
                continue

            for model_name, backtest_result in model_results.items():
                if not isinstance(model_name, str) or not model_name.strip():
                    warnings.append(
                        f"Window {window_index} contains an invalid model name."
                    )
                    continue

                if not hasattr(backtest_result, "markets"):
                    warnings.append(
                        f"{model_name}: window {window_index} has no markets."
                    )
                    continue

                markets = backtest_result.markets

                if not isinstance(markets, dict):
                    warnings.append(
                        f"{model_name}: window {window_index} markets "
                        "must be a dictionary."
                    )
                    continue

                for market_name, metrics in markets.items():
                    if (
                        not isinstance(market_name, str)
                        or not market_name.strip()
                    ):
                        warnings.append(
                            f"{model_name}: invalid market name in "
                            f"window {window_index}."
                        )
                        continue

                    valid, reason = self._validate_metrics(metrics)

                    if not valid:
                        market_warnings.setdefault(
                            market_name,
                            [],
                        ).append(
                            f"{model_name}, window {window_index}: {reason}"
                        )
                        continue

                    collected.setdefault(
                        model_name,
                        {},
                    ).setdefault(
                        market_name,
                        [],
                    ).append(metrics)

        all_markets = sorted({
            market_name
            for model_markets in collected.values()
            for market_name in model_markets
        })

        market_results: dict[str, MarketModelSelection] = {}
        selected_models: dict[str, str] = {}

        for market_name in all_markets:
            candidates: list[ModelMarketPerformance] = []
            local_warnings = list(
                market_warnings.get(market_name, [])
            )

            for model_name, model_markets in collected.items():
                window_metrics = model_markets.get(market_name)

                if not window_metrics:
                    continue

                performance = self._aggregate_model_market(
                    model_name,
                    market_name,
                    window_metrics,
                )

                if performance.window_count < self.minimum_windows:
                    local_warnings.append(
                        f"{model_name}: only "
                        f"{performance.window_count} valid windows; "
                        f"{self.minimum_windows} required."
                    )
                    continue

                if performance.sample_count < self.minimum_samples:
                    local_warnings.append(
                        f"{model_name}: only "
                        f"{performance.sample_count} samples; "
                        f"{self.minimum_samples} required."
                    )
                    continue

                candidates.append(performance)

            candidates.sort(key=self._ranking_key)

            for rank, candidate in enumerate(candidates, start=1):
                candidate.rank = rank

            selected_model = (
                candidates[0].model_name if candidates else None
            )

            if selected_model is None:
                local_warnings.append(
                    f"No model met the selection requirements for "
                    f"market '{market_name}'."
                )
            else:
                selected_models[market_name] = selected_model

            market_results[market_name] = MarketModelSelection(
                market=market_name,
                selected_model=selected_model,
                candidates=candidates,
                warnings=local_warnings,
            )

        if not market_results:
            warnings.append(
                "No valid model and market performance data was available."
            )

        return PredictionModelSelectionResult(
            selected_models=selected_models,
            market_results=market_results,
            minimum_samples=self.minimum_samples,
            minimum_windows=self.minimum_windows,
            warnings=warnings,
        )
