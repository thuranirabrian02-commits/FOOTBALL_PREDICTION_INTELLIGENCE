
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd

from .poisson_prediction_engine import (
    PoissonPredictionEngine,
    PoissonPredictionError,
)


class DixonColesPredictionError(Exception):
    """Raised when Dixon-Coles prediction cannot be completed."""


@dataclass
class DixonColesPredictionResult:
    """Contains Dixon-Coles-adjusted fixture probabilities."""

    home_team: str
    away_team: str

    home_expected_goals: float
    away_expected_goals: float
    expected_total_goals: float

    rho: float

    home_win_probability: float
    draw_probability: float
    away_win_probability: float

    over_under_probabilities: dict[str, float]
    btts_probabilities: dict[str, float]

    scoreline_probabilities: dict[str, float]
    most_likely_scoreline: str
    most_likely_scoreline_probability: float

    probability_mass_covered: float
    low_score_adjustments: dict[str, float]
    data_quality: dict[str, Any]
    warnings: list[str]

    def summary(self) -> dict[str, Any]:
        """Return a serializable prediction summary."""
        return {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "home_expected_goals": self.home_expected_goals,
            "away_expected_goals": self.away_expected_goals,
            "expected_total_goals": self.expected_total_goals,
            "rho": self.rho,
            "home_win_probability": self.home_win_probability,
            "draw_probability": self.draw_probability,
            "away_win_probability": self.away_win_probability,
            "over_under_probabilities": dict(
                self.over_under_probabilities
            ),
            "btts_probabilities": dict(self.btts_probabilities),
            "most_likely_scoreline": self.most_likely_scoreline,
            "most_likely_scoreline_probability": (
                self.most_likely_scoreline_probability
            ),
            "probability_mass_covered": self.probability_mass_covered,
            "low_score_adjustments": dict(self.low_score_adjustments),
            "data_quality": dict(self.data_quality),
            "warnings": list(self.warnings),
        }


class DixonColesPredictionEngine:
    """
    Dixon-Coles low-score correction applied to an independent Poisson model.

    The underlying expected goals and historical data validation come from
    PoissonPredictionEngine. Dixon-Coles then adjusts the probabilities of:

        0-0: 1 - home_lambda * away_lambda * rho
        0-1: 1 + home_lambda * rho
        1-0: 1 + away_lambda * rho
        1-1: 1 - rho

    All other scoreline probabilities retain their Poisson values before
    the complete matrix is normalized.

    The rho parameter must be evaluated using chronological backtesting.
    The default is a starting value, not a fitted or calibrated estimate.
    """

    def __init__(
        self,
        max_matches: int = 20,
        minimum_matches: int = 5,
        probability_tolerance: float = 1e-12,
        rho: float = -0.10,
    ) -> None:
        if (
            isinstance(rho, bool)
            or not isinstance(rho, (int, float))
            or not isfinite(float(rho))
            or not -1.0 <= float(rho) <= 1.0
        ):
            raise DixonColesPredictionError(
                "rho must be a finite number between -1 and 1."
            )

        try:
            self.poisson_engine = PoissonPredictionEngine(
                max_matches=max_matches,
                minimum_matches=minimum_matches,
                probability_tolerance=probability_tolerance,
            )
        except PoissonPredictionError as exc:
            raise DixonColesPredictionError(str(exc)) from exc

        self.rho = float(rho)

    @staticmethod
    def _build_probability_matrix(
        scoreline_probabilities: dict[str, float],
    ) -> np.ndarray:
        """Convert the Poisson scoreline dictionary into a numeric matrix."""
        if not scoreline_probabilities:
            raise DixonColesPredictionError(
                "The baseline Poisson scoreline distribution is empty."
            )

        parsed: list[tuple[int, int, float]] = []

        for scoreline, probability in scoreline_probabilities.items():
            try:
                home_text, away_text = scoreline.split("-", maxsplit=1)
                home_goals = int(home_text)
                away_goals = int(away_text)
                value = float(probability)
            except (AttributeError, TypeError, ValueError) as exc:
                raise DixonColesPredictionError(
                    "The baseline contains an invalid scoreline."
                ) from exc

            if (
                home_goals < 0
                or away_goals < 0
                or not isfinite(value)
                or value < 0
            ):
                raise DixonColesPredictionError(
                    "The baseline contains an invalid score probability."
                )

            parsed.append((home_goals, away_goals, value))

        rows = max(2, max(item[0] for item in parsed) + 1)
        columns = max(2, max(item[1] for item in parsed) + 1)

        matrix = np.zeros((rows, columns), dtype=float)

        for home_goals, away_goals, probability in parsed:
            matrix[home_goals, away_goals] = probability

        if not np.isfinite(matrix).all() or matrix.sum() <= 0:
            raise DixonColesPredictionError(
                "The baseline scoreline matrix is invalid."
            )

        return matrix

    @staticmethod
    def _correction_factors(
        home_expected_goals: float,
        away_expected_goals: float,
        rho: float,
    ) -> dict[str, float]:
        """Calculate the four standard Dixon-Coles correction factors."""
        home_lambda = home_expected_goals
        away_lambda = away_expected_goals

        return {
            "0-0": 1.0 - home_lambda * away_lambda * rho,
            "0-1": 1.0 + home_lambda * rho,
            "1-0": 1.0 + away_lambda * rho,
            "1-1": 1.0 - rho,
        }

    @staticmethod
    def _market_probabilities(
        probability_matrix: np.ndarray,
    ) -> tuple[
        float,
        float,
        float,
        dict[str, float],
        dict[str, float],
        dict[str, float],
        str,
        float,
    ]:
        """Calculate all requested markets from the corrected matrix."""
        home_win = float(np.tril(probability_matrix, k=-1).sum())
        draw = float(np.trace(probability_matrix))
        away_win = float(np.triu(probability_matrix, k=1).sum())

        total_goals = (
            np.arange(probability_matrix.shape[0])[:, None]
            + np.arange(probability_matrix.shape[1])[None, :]
        )

        over_under: dict[str, float] = {}

        for line in (1.5, 2.5, 3.5):
            key = str(line).replace(".", "_")
            over_under[f"over_{key}"] = float(
                probability_matrix[total_goals > line].sum()
            )
            over_under[f"under_{key}"] = float(
                probability_matrix[total_goals < line].sum()
            )

        btts_yes = float(probability_matrix[1:, 1:].sum())
        btts = {
            "yes": btts_yes,
            "no": 1.0 - btts_yes,
        }

        scorelines: dict[str, float] = {}

        for home_goals in range(probability_matrix.shape[0]):
            for away_goals in range(probability_matrix.shape[1]):
                scorelines[f"{home_goals}-{away_goals}"] = float(
                    probability_matrix[home_goals, away_goals]
                )

        most_likely = max(scorelines, key=scorelines.get)

        return (
            home_win,
            draw,
            away_win,
            over_under,
            btts,
            scorelines,
            most_likely,
            scorelines[most_likely],
        )

    def analyze(
        self,
        matches: pd.DataFrame,
        home_team: str,
        away_team: str,
        as_of_date: (
            str | date | datetime | pd.Timestamp | None
        ) = None,
    ) -> DixonColesPredictionResult:
        """Generate a Dixon-Coles-adjusted prediction for one fixture."""
        try:
            baseline = self.poisson_engine.analyze(
                matches=matches,
                home_team=home_team,
                away_team=away_team,
                as_of_date=as_of_date,
            )
        except PoissonPredictionError as exc:
            raise DixonColesPredictionError(str(exc)) from exc

        matrix = self._build_probability_matrix(
            baseline.scoreline_probabilities
        )

        factors = self._correction_factors(
            baseline.home_expected_goals,
            baseline.away_expected_goals,
            self.rho,
        )

        for scoreline, factor in factors.items():
            if not isfinite(factor) or factor <= 0:
                raise DixonColesPredictionError(
                    f"rho={self.rho} produces a non-positive correction "
                    f"factor for scoreline {scoreline}. Adjust rho or "
                    "fit it using historical data."
                )

        # Apply the standard low-score correction.
        for scoreline, factor in factors.items():
            home_goals, away_goals = map(int, scoreline.split("-"))
            matrix[home_goals, away_goals] *= factor

        corrected_mass = float(matrix.sum())

        if (
            not isfinite(corrected_mass)
            or corrected_mass <= 0
            or not np.isfinite(matrix).all()
            or (matrix < 0).any()
        ):
            raise DixonColesPredictionError(
                "The corrected scoreline distribution is invalid."
            )

        # Normalize so all derived market probabilities share one
        # consistent probability distribution.
        matrix /= corrected_mass

        (
            home_win,
            draw,
            away_win,
            over_under,
            btts,
            scorelines,
            most_likely,
            most_likely_probability,
        ) = self._market_probabilities(matrix)

        total_market_probability = home_win + draw + away_win

        if not np.isclose(
            total_market_probability,
            1.0,
            atol=1e-10,
        ):
            raise DixonColesPredictionError(
                "Corrected 1X2 probabilities do not sum to one."
            )

        warnings = list(baseline.warnings)
        warnings.append(
            "Dixon-Coles rho is configurable and has not been calibrated "
            "unless separately fitted and validated."
        )

        data_quality = dict(baseline.data_quality)
        data_quality.update(
            {
                "prediction_model": "dixon_coles",
                "baseline_model": "independent_poisson",
                "rho": self.rho,
                "low_score_correction_applied": True,
            }
        )

        return DixonColesPredictionResult(
            home_team=baseline.home_team,
            away_team=baseline.away_team,
            home_expected_goals=baseline.home_expected_goals,
            away_expected_goals=baseline.away_expected_goals,
            expected_total_goals=baseline.expected_total_goals,
            rho=self.rho,
            home_win_probability=home_win,
            draw_probability=draw,
            away_win_probability=away_win,
            over_under_probabilities=over_under,
            btts_probabilities=btts,
            scoreline_probabilities=scorelines,
            most_likely_scoreline=most_likely,
            most_likely_scoreline_probability=most_likely_probability,
            probability_mass_covered=baseline.probability_mass_covered,
            low_score_adjustments=factors,
            data_quality=data_quality,
            warnings=warnings,
        )
