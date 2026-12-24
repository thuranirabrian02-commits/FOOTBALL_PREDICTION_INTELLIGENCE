
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression


class ProbabilityCalibrationError(Exception):
    """Raised when probability calibration cannot be completed."""


@dataclass
class CalibrationMetrics:
    """Performance metrics for calibrated probabilities."""

    sample_count: int
    brier_score: float
    log_loss: float
    expected_calibration_error: float

    def summary(self) -> dict[str, Any]:
        return asdict(self)


class ProbabilityCalibrationEngine:
    """
    Calibrates predicted probabilities using historical outcomes.

    Binary markets use isotonic regression.
    Three-class 1X2 markets use temperature scaling.

    Important:
    Metrics calculated during fitting are training diagnostics.
    Independent chronological validation is required before
    trusting calibrated probabilities in production.
    """

    def __init__(
        self,
        minimum_samples: int = 30,
        calibration_bins: int = 10,
        epsilon: float = 1e-7,
    ) -> None:
        if (
            not isinstance(minimum_samples, int)
            or isinstance(minimum_samples, bool)
            or minimum_samples < 10
        ):
            raise ProbabilityCalibrationError(
                "minimum_samples must be an integer of at least 10."
            )

        if (
            not isinstance(calibration_bins, int)
            or isinstance(calibration_bins, bool)
            or not 2 <= calibration_bins <= 100
        ):
            raise ProbabilityCalibrationError(
                "calibration_bins must be an integer between 2 and 100."
            )

        if (
            not np.isfinite(epsilon)
            or not 0 < epsilon < 0.01
        ):
            raise ProbabilityCalibrationError(
                "epsilon must be greater than 0 and less than 0.01."
            )

        self.minimum_samples = minimum_samples
        self.calibration_bins = calibration_bins
        self.epsilon = float(epsilon)

        self._binary_models: dict[str, IsotonicRegression] = {}
        self._multiclass_temperatures: dict[str, float] = {}
        self._model_samples: dict[str, int] = {}

    @staticmethod
    def _market_name(market: str) -> str:
        if not isinstance(market, str) or not market.strip():
            raise ProbabilityCalibrationError(
                "market must be a non-empty string."
            )
        return market.strip().lower()

    @staticmethod
    def _parse_dates(
        prediction_dates: Any,
        event_dates: Any,
    ) -> tuple[pd.Series, pd.Series]:
        predictions = pd.to_datetime(
            prediction_dates,
            errors="coerce",
            utc=True,
        )
        events = pd.to_datetime(
            event_dates,
            errors="coerce",
            utc=True,
        )

        predictions = pd.Series(predictions).reset_index(drop=True)
        events = pd.Series(events).reset_index(drop=True)

        if len(predictions) != len(events):
            raise ProbabilityCalibrationError(
                "prediction_dates and event_dates must have equal lengths."
            )

        if predictions.isna().any() or events.isna().any():
            raise ProbabilityCalibrationError(
                "Prediction and event dates must contain valid dates."
            )

        if not (predictions < events).all():
            raise ProbabilityCalibrationError(
                "Every prediction timestamp must precede its event date."
            )

        return predictions, events

    def _validate_history(
        self,
        probabilities: Any,
        outcomes: Any,
        prediction_dates: Any,
        event_dates: Any,
        as_of_date: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        probs = np.asarray(probabilities, dtype=float)
        targets = np.asarray(outcomes)

        if probs.ndim != 1 or targets.ndim != 1:
            raise ProbabilityCalibrationError(
                "Binary probabilities and outcomes must be one-dimensional."
            )

        if len(probs) != len(targets):
            raise ProbabilityCalibrationError(
                "Probabilities and outcomes must have equal lengths."
            )

        if len(probs) < self.minimum_samples:
            raise ProbabilityCalibrationError(
                f"At least {self.minimum_samples} calibration samples are required."
            )

        if not np.isfinite(probs).all():
            raise ProbabilityCalibrationError(
                "Probabilities must contain only finite values."
            )

        if ((probs < 0) | (probs > 1)).any():
            raise ProbabilityCalibrationError(
                "Binary probabilities must be between 0 and 1."
            )

        if not np.isin(targets, [0, 1]).all():
            raise ProbabilityCalibrationError(
                "Binary outcomes must contain only 0 and 1."
            )

        targets = targets.astype(int)

        if len(np.unique(targets)) != 2:
            raise ProbabilityCalibrationError(
                "Binary calibration requires both outcome classes."
            )

        _, events = self._parse_dates(
            prediction_dates,
            event_dates,
        )

        if len(events) != len(probs):
            raise ProbabilityCalibrationError(
                "Date arrays must match the number of calibration samples."
            )

        cutoff = pd.to_datetime(as_of_date, errors="coerce", utc=True)

        if pd.isna(cutoff):
            raise ProbabilityCalibrationError(
                "as_of_date must be a valid date."
            )

        if not (events < cutoff).all():
            raise ProbabilityCalibrationError(
                "All calibration fixtures must have finished before as_of_date."
            )

        return probs, targets

    def _validate_multiclass_history(
        self,
        probabilities: Any,
        outcomes: Any,
        prediction_dates: Any,
        event_dates: Any,
        as_of_date: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        probs = np.asarray(probabilities, dtype=float)
        targets = np.asarray(outcomes)

        if probs.ndim != 2 or probs.shape[1] != 3:
            raise ProbabilityCalibrationError(
                "Multiclass probabilities must have shape (n_samples, 3)."
            )

        if targets.ndim != 1:
            raise ProbabilityCalibrationError(
                "Multiclass outcomes must be one-dimensional."
            )

        if len(probs) != len(targets):
            raise ProbabilityCalibrationError(
                "Probabilities and outcomes must have equal lengths."
            )

        if len(probs) < self.minimum_samples:
            raise ProbabilityCalibrationError(
                f"At least {self.minimum_samples} calibration samples are required."
            )

        if not np.isfinite(probs).all():
            raise ProbabilityCalibrationError(
                "Probabilities must contain only finite values."
            )

        if ((probs < 0) | (probs > 1)).any():
            raise ProbabilityCalibrationError(
                "Multiclass probabilities must be between 0 and 1."
            )

        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
            raise ProbabilityCalibrationError(
                "Each multiclass probability row must sum to 1."
            )

        if not np.isin(targets, [0, 1, 2]).all():
            raise ProbabilityCalibrationError(
                "Multiclass outcomes must be encoded as 0, 1, or 2."
            )

        targets = targets.astype(int)

        if len(np.unique(targets)) != 3:
            raise ProbabilityCalibrationError(
                "Multiclass calibration requires all three outcome classes."
            )

        _, events = self._parse_dates(
            prediction_dates,
            event_dates,
        )

        if len(events) != len(probs):
            raise ProbabilityCalibrationError(
                "Date arrays must match the number of calibration samples."
            )

        cutoff = pd.to_datetime(as_of_date, errors="coerce", utc=True)

        if pd.isna(cutoff):
            raise ProbabilityCalibrationError(
                "as_of_date must be a valid date."
            )

        if not (events < cutoff).all():
            raise ProbabilityCalibrationError(
                "All calibration fixtures must have finished before as_of_date."
            )

        return probs, targets

    def _expected_calibration_error(
        self,
        probabilities: np.ndarray,
        outcomes: np.ndarray,
    ) -> float:
        confidences = np.asarray(probabilities, dtype=float)
        targets = np.asarray(outcomes, dtype=float)

        bins = np.linspace(0.0, 1.0, self.calibration_bins + 1)
        ece = 0.0

        for index in range(self.calibration_bins):
            lower = bins[index]
            upper = bins[index + 1]

            if index == self.calibration_bins - 1:
                mask = (
                    (confidences >= lower)
                    & (confidences <= upper)
                )
            else:
                mask = (
                    (confidences >= lower)
                    & (confidences < upper)
                )

            if not mask.any():
                continue

            accuracy = targets[mask].mean()
            confidence = confidences[mask].mean()

            ece += (
                mask.sum() / len(confidences)
            ) * abs(accuracy - confidence)

        return float(ece)

    def _binary_metrics(
        self,
        probabilities: np.ndarray,
        outcomes: np.ndarray,
    ) -> CalibrationMetrics:
        probs = np.clip(
            probabilities,
            self.epsilon,
            1.0 - self.epsilon,
        )

        brier = np.mean((probs - outcomes) ** 2)

        log_loss_value = -np.mean(
            outcomes * np.log(probs)
            + (1 - outcomes) * np.log(1 - probs)
        )

        ece = self._expected_calibration_error(
            probs,
            outcomes,
        )

        return CalibrationMetrics(
            sample_count=len(outcomes),
            brier_score=float(brier),
            log_loss=float(log_loss_value),
            expected_calibration_error=ece,
        )

    def _multiclass_metrics(
        self,
        probabilities: np.ndarray,
        outcomes: np.ndarray,
    ) -> CalibrationMetrics:
        probs = np.clip(
            probabilities,
            self.epsilon,
            1.0,
        )

        probs = probs / probs.sum(axis=1, keepdims=True)

        one_hot = np.eye(3)[outcomes]

        brier = np.mean(
            np.sum((probs - one_hot) ** 2, axis=1)
        )

        selected = probs[
            np.arange(len(outcomes)),
            outcomes,
        ]

        log_loss_value = -np.mean(np.log(selected))

        confidences = probs.max(axis=1)
        predictions = probs.argmax(axis=1)
        correct = (predictions == outcomes).astype(float)

        ece = self._expected_calibration_error(
            confidences,
            correct,
        )

        return CalibrationMetrics(
            sample_count=len(outcomes),
            brier_score=float(brier),
            log_loss=float(log_loss_value),
            expected_calibration_error=ece,
        )

    def fit_binary(
        self,
        market: str,
        probabilities: Any,
        outcomes: Any,
        prediction_dates: Any,
        event_dates: Any,
        as_of_date: Any,
    ) -> CalibrationMetrics:
        market = self._market_name(market)

        probs, targets = self._validate_history(
            probabilities,
            outcomes,
            prediction_dates,
            event_dates,
            as_of_date,
        )

        model = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            out_of_bounds="clip",
        )

        model.fit(probs, targets)

        calibrated = model.predict(probs)

        self._binary_models[market] = model
        self._model_samples[f"binary:{market}"] = len(probs)

        return self._binary_metrics(
            calibrated,
            targets,
        )

    def calibrate_binary(
        self,
        market: str,
        probabilities: Any,
    ) -> np.ndarray:
        market = self._market_name(market)

        if market not in self._binary_models:
            raise ProbabilityCalibrationError(
                f"No fitted binary calibration model exists for '{market}'."
            )

        probs = np.asarray(probabilities, dtype=float)

        if probs.ndim != 1:
            raise ProbabilityCalibrationError(
                "Binary probabilities must be one-dimensional."
            )

        if not np.isfinite(probs).all():
            raise ProbabilityCalibrationError(
                "Probabilities must contain only finite values."
            )

        if ((probs < 0) | (probs > 1)).any():
            raise ProbabilityCalibrationError(
                "Binary probabilities must be between 0 and 1."
            )

        calibrated = self._binary_models[market].predict(probs)

        return np.clip(
            calibrated,
            0.0,
            1.0,
        )

    def evaluate_binary(
        self,
        probabilities: Any,
        outcomes: Any,
    ) -> CalibrationMetrics:
        probs = np.asarray(probabilities, dtype=float)
        targets = np.asarray(outcomes)

        if probs.ndim != 1 or targets.ndim != 1:
            raise ProbabilityCalibrationError(
                "Binary probabilities and outcomes must be one-dimensional."
            )

        if len(probs) != len(targets) or len(probs) == 0:
            raise ProbabilityCalibrationError(
                "Evaluation probabilities and outcomes must have equal non-zero lengths."
            )

        if not np.isfinite(probs).all():
            raise ProbabilityCalibrationError(
                "Probabilities must contain only finite values."
            )

        if ((probs < 0) | (probs > 1)).any():
            raise ProbabilityCalibrationError(
                "Binary probabilities must be between 0 and 1."
            )

        if not np.isin(targets, [0, 1]).all():
            raise ProbabilityCalibrationError(
                "Binary outcomes must contain only 0 and 1."
            )

        return self._binary_metrics(
            probs,
            targets.astype(int),
        )

    def fit_multiclass(
        self,
        market: str,
        probabilities: Any,
        outcomes: Any,
        prediction_dates: Any,
        event_dates: Any,
        as_of_date: Any,
    ) -> CalibrationMetrics:
        market = self._market_name(market)

        probs, targets = self._validate_multiclass_history(
            probabilities,
            outcomes,
            prediction_dates,
            event_dates,
            as_of_date,
        )

        logits = np.log(
            np.clip(probs, self.epsilon, 1.0)
        )

        def objective(temperature: float) -> float:
            calibrated = softmax(
                logits / temperature,
                axis=1,
            )

            selected = calibrated[
                np.arange(len(targets)),
                targets,
            ]

            return float(
                -np.mean(
                    np.log(
                        np.clip(
                            selected,
                            self.epsilon,
                            1.0,
                        )
                    )
                )
            )

        result = minimize_scalar(
            objective,
            bounds=(0.05, 10.0),
            method="bounded",
        )

        if not result.success or not np.isfinite(result.x):
            raise ProbabilityCalibrationError(
                "Temperature scaling optimization failed."
            )

        temperature = float(result.x)

        calibrated = softmax(
            logits / temperature,
            axis=1,
        )

        self._multiclass_temperatures[market] = temperature
        self._model_samples[f"multiclass:{market}"] = len(probs)

        return self._multiclass_metrics(
            calibrated,
            targets,
        )

    def calibrate_multiclass(
        self,
        market: str,
        probabilities: Any,
    ) -> np.ndarray:
        market = self._market_name(market)

        if market not in self._multiclass_temperatures:
            raise ProbabilityCalibrationError(
                f"No fitted multiclass calibration model exists for '{market}'."
            )

        probs = np.asarray(probabilities, dtype=float)

        if probs.ndim != 2 or probs.shape[1] != 3:
            raise ProbabilityCalibrationError(
                "Multiclass probabilities must have shape (n_samples, 3)."
            )

        if not np.isfinite(probs).all():
            raise ProbabilityCalibrationError(
                "Probabilities must contain only finite values."
            )

        if ((probs < 0) | (probs > 1)).any():
            raise ProbabilityCalibrationError(
                "Probabilities must be between 0 and 1."
            )

        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
            raise ProbabilityCalibrationError(
                "Each probability row must sum to 1."
            )

        logits = np.log(
            np.clip(probs, self.epsilon, 1.0)
        )

        temperature = self._multiclass_temperatures[market]

        return softmax(
            logits / temperature,
            axis=1,
        )

    def evaluate_multiclass(
        self,
        probabilities: Any,
        outcomes: Any,
    ) -> CalibrationMetrics:
        probs = np.asarray(probabilities, dtype=float)
        targets = np.asarray(outcomes)

        if probs.ndim != 2 or probs.shape[1] != 3:
            raise ProbabilityCalibrationError(
                "Multiclass probabilities must have shape (n_samples, 3)."
            )

        if targets.ndim != 1:
            raise ProbabilityCalibrationError(
                "Multiclass outcomes must be one-dimensional."
            )

        if len(probs) != len(targets) or len(probs) == 0:
            raise ProbabilityCalibrationError(
                "Evaluation probabilities and outcomes must have equal non-zero lengths."
            )

        if not np.isfinite(probs).all():
            raise ProbabilityCalibrationError(
                "Probabilities must contain only finite values."
            )

        if ((probs < 0) | (probs > 1)).any():
            raise ProbabilityCalibrationError(
                "Probabilities must be between 0 and 1."
            )

        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
            raise ProbabilityCalibrationError(
                "Each probability row must sum to 1."
            )

        if not np.isin(targets, [0, 1, 2]).all():
            raise ProbabilityCalibrationError(
                "Multiclass outcomes must be encoded as 0, 1, or 2."
            )

        return self._multiclass_metrics(
            probs,
            targets.astype(int),
        )

    def get_model_info(self) -> dict[str, Any]:
        """Return fitted model methods and their training sample counts."""

        binary_models = {
            market: {
                "method": "isotonic_regression",
                "training_samples": self._model_samples.get(
                    f"binary:{market}",
                    0,
                ),
            }
            for market in self._binary_models
        }

        multiclass_models = {
            market: {
                "method": "temperature_scaling",
                "temperature": temperature,
                "training_samples": self._model_samples.get(
                    f"multiclass:{market}",
                    0,
                ),
            }
            for market, temperature in self._multiclass_temperatures.items()
        }

        return {
            "binary_models": binary_models,
            "multiclass_models": multiclass_models,
        }
