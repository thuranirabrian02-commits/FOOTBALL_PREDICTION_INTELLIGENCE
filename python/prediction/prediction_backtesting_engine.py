
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
import math
from typing import Any


class PredictionBacktestingError(Exception):
    """Raised when prediction backtesting cannot be completed."""


@dataclass
class MarketBacktestMetrics:
    """Performance metrics for one market."""

    market: str
    sample_count: int
    accuracy: float
    brier_score: float
    log_loss: float
    expected_calibration_error: float
    correct_predictions: int
    average_confidence: float


@dataclass
class PredictionBacktestResult:
    """Complete prediction backtesting report."""

    model_name: str | None
    model_version: str | None
    prediction_count: int
    settled_prediction_count: int
    evaluated_prediction_count: int
    markets: dict[str, MarketBacktestMetrics]
    skipped_market_count: int
    missing_market_count: int
    warnings: list[str] = field(default_factory=list)


class PredictionBacktestingEngine:
    """
    Retrospective evaluation of stored football predictions.

    This engine evaluates probability quality, not betting profitability.
    It does not calculate ROI because verified historical odds are required
    for that calculation.

    Supported market data structure:

        market_probabilities = {
            "1x2": {
                "home": 0.60,
                "draw": 0.25,
                "away": 0.15,
            }
        }

        actual_outcome = {
            "market_outcomes": {
                "1x2": {
                    "home": 1,
                    "draw": 0,
                    "away": 0,
                }
            }
        }
    """

    def __init__(
        self,
        history_engine: Any,
        calibration_bins: int = 10,
        probability_tolerance: float = 1e-6,
        epsilon: float = 1e-15,
    ) -> None:
        if history_engine is None:
            raise PredictionBacktestingError(
                "history_engine cannot be None."
            )

        if (
            isinstance(calibration_bins, bool)
            or not isinstance(calibration_bins, int)
            or calibration_bins < 1
        ):
            raise PredictionBacktestingError(
                "calibration_bins must be a positive integer."
            )

        if (
            not isinstance(probability_tolerance, (int, float))
            or isinstance(probability_tolerance, bool)
            or not math.isfinite(probability_tolerance)
            or probability_tolerance <= 0
        ):
            raise PredictionBacktestingError(
                "probability_tolerance must be a positive finite number."
            )

        if (
            not isinstance(epsilon, (int, float))
            or isinstance(epsilon, bool)
            or not math.isfinite(epsilon)
            or not 0 < epsilon < 0.5
        ):
            raise PredictionBacktestingError(
                "epsilon must be between 0 and 0.5."
            )

        if not callable(getattr(history_engine, "get_predictions", None)):
            raise PredictionBacktestingError(
                "history_engine must provide get_predictions()."
            )

        self.history_engine = history_engine
        self.calibration_bins = calibration_bins
        self.probability_tolerance = float(probability_tolerance)
        self.epsilon = float(epsilon)

    @staticmethod
    def _parse_datetime(
        value: str | datetime | date | None,
        field_name: str,
    ) -> datetime | None:
        if value is None:
            return None

        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, date):
            parsed = datetime.combine(value, datetime.min.time())
        elif isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(
                    value.replace("Z", "+00:00")
                )
            except ValueError as exc:
                raise PredictionBacktestingError(
                    f"{field_name} must be a valid ISO date or datetime."
                ) from exc
        else:
            raise PredictionBacktestingError(
                f"{field_name} must be a string, date, datetime, or None."
            )

        return parsed

    @staticmethod
    def _normalise_datetime(value: datetime) -> datetime:
        """Convert aware timestamps to naive UTC for safe comparison."""
        if value.tzinfo is not None:
            return value.astimezone(
                __import__("datetime").timezone.utc
            ).replace(tzinfo=None)
        return value

    def _validate_date_range(
        self,
        start: str | datetime | date | None,
        end: str | datetime | date | None,
        start_name: str,
        end_name: str,
    ) -> tuple[datetime | None, datetime | None]:
        parsed_start = self._parse_datetime(start, start_name)
        parsed_end = self._parse_datetime(end, end_name)

        if parsed_start is not None:
            parsed_start = self._normalise_datetime(parsed_start)

        if parsed_end is not None:
            parsed_end = self._normalise_datetime(parsed_end)

        if (
            parsed_start is not None
            and parsed_end is not None
            and parsed_start > parsed_end
        ):
            raise PredictionBacktestingError(
                f"{start_name} cannot be later than {end_name}."
            )

        return parsed_start, parsed_end

    @staticmethod
    def _record_datetime(
        record: dict[str, Any],
        field_name: str,
    ) -> datetime | None:
        value = record.get(field_name)

        if value is None:
            return None

        try:
            if isinstance(value, datetime):
                parsed = value
            elif isinstance(value, date):
                parsed = datetime.combine(value, datetime.min.time())
            elif isinstance(value, str):
                parsed = datetime.fromisoformat(
                    value.replace("Z", "+00:00")
                )
            else:
                return None

            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(
                    __import__("datetime").timezone.utc
                ).replace(tzinfo=None)

            return parsed

        except (TypeError, ValueError):
            return None

    def _validate_market_data(
        self,
        probabilities: Any,
        outcomes: Any,
    ) -> tuple[list[str], list[float], list[int]] | None:
        if not isinstance(probabilities, dict):
            return None

        if not isinstance(outcomes, dict):
            return None

        if not probabilities or set(probabilities) != set(outcomes):
            return None

        selections = list(probabilities.keys())

        if not all(isinstance(key, str) and key for key in selections):
            return None

        probability_values: list[float] = []
        outcome_values: list[int] = []

        for selection in selections:
            probability = probabilities[selection]
            outcome = outcomes[selection]

            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not math.isfinite(probability)
                or probability < 0
                or probability > 1
            ):
                return None

            if (
                isinstance(outcome, bool)
                or not isinstance(outcome, int)
                or outcome not in (0, 1)
            ):
                return None

            probability_values.append(float(probability))
            outcome_values.append(outcome)

        probability_sum = sum(probability_values)

        if not math.isclose(
            probability_sum,
            1.0,
            rel_tol=0.0,
            abs_tol=self.probability_tolerance,
        ):
            return None

        if sum(outcome_values) != 1:
            return None

        return selections, probability_values, outcome_values

    def _calculate_market_metrics(
        self,
        market: str,
        samples: list[tuple[list[float], list[int]]],
    ) -> MarketBacktestMetrics:
        sample_count = len(samples)

        if sample_count == 0:
            raise PredictionBacktestingError(
                "Cannot calculate metrics without valid samples."
            )

        correct_predictions = 0
        brier_total = 0.0
        log_loss_total = 0.0
        confidence_total = 0.0

        calibration_bins: list[list[tuple[float, float]]] = [
            [] for _ in range(self.calibration_bins)
        ]

        for probabilities, outcomes in samples:
            max_probability = max(probabilities)

            # A tied maximum is treated as correct if the actual selection
            # is among the tied most-probable selections.
            predicted_indices = {
                index
                for index, probability in enumerate(probabilities)
                if math.isclose(
                    probability,
                    max_probability,
                    rel_tol=0.0,
                    abs_tol=self.probability_tolerance,
                )
            }

            actual_index = outcomes.index(1)
            is_correct = float(actual_index in predicted_indices)

            if is_correct:
                correct_predictions += 1

            brier_total += sum(
                (probability - outcome) ** 2
                for probability, outcome in zip(probabilities, outcomes)
            )

            actual_probability = probabilities[actual_index]
            clipped_probability = min(
                max(actual_probability, self.epsilon),
                1.0 - self.epsilon,
            )
            log_loss_total -= math.log(clipped_probability)

            confidence_total += max_probability

            bin_index = min(
                int(max_probability * self.calibration_bins),
                self.calibration_bins - 1,
            )
            calibration_bins[bin_index].append(
                (max_probability, is_correct)
            )

        ece = 0.0

        for calibration_bin in calibration_bins:
            if not calibration_bin:
                continue

            average_confidence = sum(
                item[0] for item in calibration_bin
            ) / len(calibration_bin)

            average_accuracy = sum(
                item[1] for item in calibration_bin
            ) / len(calibration_bin)

            ece += (
                len(calibration_bin) / sample_count
            ) * abs(average_accuracy - average_confidence)

        return MarketBacktestMetrics(
            market=market,
            sample_count=sample_count,
            accuracy=correct_predictions / sample_count,
            brier_score=brier_total / sample_count,
            log_loss=log_loss_total / sample_count,
            expected_calibration_error=ece,
            correct_predictions=correct_predictions,
            average_confidence=confidence_total / sample_count,
        )

    def evaluate(
        self,
        model_name: str | None = None,
        model_version: str | None = None,
        market: str | None = None,
        prediction_start: str | datetime | date | None = None,
        prediction_end: str | datetime | date | None = None,
        fixture_start: str | datetime | date | None = None,
        fixture_end: str | datetime | date | None = None,
        as_of_date: str | datetime | date | None = None,
    ) -> PredictionBacktestResult:
        """
        Evaluate settled predictions.

        Date filters:
        - prediction_start/end filter when the prediction was recorded.
        - fixture_start/end filter the scheduled fixture date.
        - as_of_date excludes predictions recorded at or after that cutoff.

        The as_of_date cutoff applies to prediction timestamps, not fixture
        dates. Evaluation is retrospective and uses only settled records.
        """

        if model_name is not None and (
            not isinstance(model_name, str) or not model_name.strip()
        ):
            raise PredictionBacktestingError(
                "model_name must be a non-empty string or None."
            )

        if model_version is not None and (
            not isinstance(model_version, str)
            or not model_version.strip()
        ):
            raise PredictionBacktestingError(
                "model_version must be a non-empty string or None."
            )

        if market is not None and (
            not isinstance(market, str) or not market.strip()
        ):
            raise PredictionBacktestingError(
                "market must be a non-empty string or None."
            )

        prediction_start_dt, prediction_end_dt = (
            self._validate_date_range(
                prediction_start,
                prediction_end,
                "prediction_start",
                "prediction_end",
            )
        )

        fixture_start_dt, fixture_end_dt = (
            self._validate_date_range(
                fixture_start,
                fixture_end,
                "fixture_start",
                "fixture_end",
            )
        )

        as_of_dt = self._parse_datetime(as_of_date, "as_of_date")
        if as_of_dt is not None:
            as_of_dt = self._normalise_datetime(as_of_dt)

        try:
            records = self.history_engine.get_predictions(
                model_name=model_name,
                settled_only=True,
            )
        except Exception as exc:
            raise PredictionBacktestingError(
                f"Could not retrieve prediction history: {exc}"
            ) from exc

        if not isinstance(records, list):
            raise PredictionBacktestingError(
                "get_predictions() must return a list."
            )

        warnings: list[str] = []
        settled_records: list[dict[str, Any]] = []

        for record in records:
            if not isinstance(record, dict):
                warnings.append(
                    "A non-dictionary prediction record was skipped."
                )
                continue

            if not isinstance(record.get("actual_outcome"), dict):
                continue

            settled_records.append(record)

        filtered_records: list[dict[str, Any]] = []

        for record in settled_records:
            prediction_dt = self._record_datetime(
                record,
                "prediction_at",
            )
            fixture_dt = self._record_datetime(
                record,
                "fixture_date",
            )

            if prediction_dt is None:
                warnings.append(
                    "A settled prediction with an invalid prediction_at "
                    "timestamp was skipped."
                )
                continue

            if fixture_dt is None:
                warnings.append(
                    "A settled prediction with an invalid fixture_date "
                    "was skipped."
                )
                continue

            if (
                prediction_start_dt is not None
                and prediction_dt < prediction_start_dt
            ):
                continue

            if (
                prediction_end_dt is not None
                and prediction_dt > prediction_end_dt
            ):
                continue

            if (
                fixture_start_dt is not None
                and fixture_dt < fixture_start_dt
            ):
                continue

            if (
                fixture_end_dt is not None
                and fixture_dt > fixture_end_dt
            ):
                continue

            if as_of_dt is not None and prediction_dt >= as_of_dt:
                continue

            if (
                model_version is not None
                and record.get("model_version") != model_version
            ):
                continue

            filtered_records.append(record)

        market_samples: dict[
            str, list[tuple[list[float], list[int]]]
        ] = {}

        skipped_market_count = 0
        missing_market_count = 0

        for record in filtered_records:
            probabilities_by_market = record.get(
                "market_probabilities"
            )
            actual_outcome = record.get("actual_outcome") or {}
            outcomes_by_market = actual_outcome.get("market_outcomes")

            if not isinstance(probabilities_by_market, dict):
                warnings.append(
                    "A prediction with invalid market_probabilities "
                    "was skipped."
                )
                skipped_market_count += 1
                continue

            if not isinstance(outcomes_by_market, dict):
                warnings.append(
                    "A settled prediction has no valid market outcomes."
                )
                skipped_market_count += 1
                continue

            markets_to_evaluate = (
                [market]
                if market is not None
                else list(probabilities_by_market.keys())
            )

            for market_name in markets_to_evaluate:
                if market_name not in probabilities_by_market:
                    missing_market_count += 1
                    continue

                if market_name not in outcomes_by_market:
                    missing_market_count += 1
                    continue

                validated = self._validate_market_data(
                    probabilities_by_market[market_name],
                    outcomes_by_market[market_name],
                )

                if validated is None:
                    skipped_market_count += 1
                    warnings.append(
                        f"Invalid probability/outcome data for market "
                        f"'{market_name}' in prediction "
                        f"'{record.get('prediction_id', 'unknown')}'."
                    )
                    continue

                _, probability_values, outcome_values = validated

                market_samples.setdefault(
                    market_name, []
                ).append((probability_values, outcome_values))

        market_metrics = {
            market_name: self._calculate_market_metrics(
                market_name,
                samples,
            )
            for market_name, samples in sorted(market_samples.items())
        }

        if not market_metrics:
            warnings.append(
                "No valid market samples were available for evaluation."
            )

        evaluated_prediction_count = len({
            record.get("prediction_id")
            for record in filtered_records
            if record.get("prediction_id") is not None
        })

        if evaluated_prediction_count == 0 and filtered_records:
            evaluated_prediction_count = len(filtered_records)

        versions = {
            str(record.get("model_version"))
            for record in filtered_records
            if record.get("model_version") is not None
        }

        result_model_version = (
            model_version
            if model_version is not None
            else next(iter(versions)) if len(versions) == 1 else None
        )

        return PredictionBacktestResult(
            model_name=model_name,
            model_version=result_model_version,
            prediction_count=len(records),
            settled_prediction_count=len(settled_records),
            evaluated_prediction_count=evaluated_prediction_count,
            markets=market_metrics,
            skipped_market_count=skipped_market_count,
            missing_market_count=missing_market_count,
            warnings=warnings,
        )
# Backward-compatible public alias.
PredictionBacktestingResult = PredictionBacktestResult