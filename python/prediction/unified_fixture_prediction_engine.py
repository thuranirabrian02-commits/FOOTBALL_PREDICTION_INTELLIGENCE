
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from python.fixture_analysis.fixture_deep_scan_engine import (
    FixtureDeepScanEngine,
    FixtureDeepScanError,
)

from .poisson_prediction_engine import (
    PoissonPredictionEngine,
    PoissonPredictionError,
)

from .dixon_coles_prediction_engine import (
    DixonColesPredictionEngine,
    DixonColesPredictionError,
)

from .probability_calibration_engine import (
    ProbabilityCalibrationError,
)

from .derived_football_markets_engine import (
    DerivedFootballMarketsEngine,
    DerivedFootballMarketsError,
    DerivedFootballMarketsResult,
)


class UnifiedFixturePredictionError(Exception):
    """Raised when unified fixture prediction cannot be completed."""


@dataclass
class ModelFixturePrediction:
    """Raw, derived and optionally calibrated predictions from one model."""

    model_name: str
    raw_market_probabilities: dict[str, dict[str, float]]
    raw_scoreline_probabilities: dict[str, float]
    calibrated_market_probabilities: dict[str, dict[str, float]]
    expected_goals: dict[str, float]
    data_quality: dict[str, Any]
    derived_markets: DerivedFootballMarketsResult | None = None
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UnifiedFixturePredictionResult:
    """Combined analysis and predictions for one football fixture."""

    home_team: str
    away_team: str
    fixture_date: str
    fixture_analysis: Any | None
    model_predictions: dict[str, ModelFixturePrediction]
    selected_models: dict[str, str]
    selected_market_probabilities: dict[str, dict[str, float]]
    calibrated_selected_market_probabilities: dict[str, dict[str, float]]
    status: str
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "fixture_date": self.fixture_date,
            "status": self.status,
            "selected_models": dict(self.selected_models),
            "selected_market_probabilities": {
                market: dict(values)
                for market, values in self.selected_market_probabilities.items()
            },
            "calibrated_selected_market_probabilities": {
                market: dict(values)
                for market, values in self.calibrated_selected_market_probabilities.items()
            },
            "model_predictions": {
                name: prediction.summary()
                for name, prediction in self.model_predictions.items()
            },
            "warnings": list(self.warnings),
        }


class UnifiedFixturePredictionEngine:
    """
    Coordinates fixture analysis, statistical prediction, calibration,
    derived markets and previously validated model selection.

    Historical match data is filtered strictly before fixture_date.

    The fixture analysis engine uses the lower-case schema, while the
    statistical prediction engines use the uppercase schema.

    Derived markets are calculated independently from each model's
    own joint scoreline probability distribution.

    Calibrators must be fitted independently for each model and only on
    historical predictions whose fixtures finished before the calibration
    cutoff. This engine never fits calibrators.
    """

    MODEL_POISSON = "Poisson"
    MODEL_DIXON_COLES = "Dixon-Coles"

    def __init__(
        self,
        fixture_analysis_engine: FixtureDeepScanEngine | None = None,
        poisson_engine: PoissonPredictionEngine | None = None,
        dixon_coles_engine: DixonColesPredictionEngine | None = None,
        calibrators_by_model: dict[str, Any] | None = None,
        model_selection_result: Any | None = None,
        derived_markets_engine: DerivedFootballMarketsEngine | None = None,
    ) -> None:
        self.fixture_analysis_engine = (
            fixture_analysis_engine or FixtureDeepScanEngine()
        )

        self.poisson_engine = (
            poisson_engine or PoissonPredictionEngine()
        )

        self.dixon_coles_engine = (
            dixon_coles_engine or DixonColesPredictionEngine()
        )

        self.derived_markets_engine = (
            derived_markets_engine or DerivedFootballMarketsEngine()
        )

        self.calibrators_by_model = dict(calibrators_by_model or {})
        self.model_selection_result = model_selection_result

    @staticmethod
    def _parse_fixture_date(value: Any) -> pd.Timestamp:
        parsed = pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
        )

        if pd.isna(parsed):
            raise UnifiedFixturePredictionError(
                "fixture_date must be a valid date or timestamp."
            )

        return parsed

    @staticmethod
    def _validate_team_name(
        value: str,
        field_name: str,
    ) -> str:
        if not isinstance(value, str) or not value.strip():
            raise UnifiedFixturePredictionError(
                f"{field_name} must be a non-empty string."
            )

        return value.strip()

    @staticmethod
    def _normalise_historical_matches(
        matches: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        if not isinstance(matches, pd.DataFrame):
            raise UnifiedFixturePredictionError(
                "matches must be a pandas DataFrame."
            )

        if matches.empty:
            raise UnifiedFixturePredictionError(
                "matches cannot be empty."
            )

        lower_columns = {
            "date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
        }

        upper_columns = {
            "Date",
            "HomeTeam",
            "AwayTeam",
            "FTHG",
            "FTAG",
        }

        source = matches.copy(deep=True)

        if lower_columns.issubset(source.columns):
            lower = source[
                [
                    "date",
                    "home_team",
                    "away_team",
                    "home_goals",
                    "away_goals",
                ]
            ].copy()

        elif upper_columns.issubset(source.columns):
            lower = source[
                [
                    "Date",
                    "HomeTeam",
                    "AwayTeam",
                    "FTHG",
                    "FTAG",
                ]
            ].copy()

            lower.columns = [
                "date",
                "home_team",
                "away_team",
                "home_goals",
                "away_goals",
            ]

        else:
            raise UnifiedFixturePredictionError(
                "matches must contain either "
                "date/home_team/away_team/home_goals/away_goals "
                "or Date/HomeTeam/AwayTeam/FTHG/FTAG."
            )

        lower["date"] = pd.to_datetime(
            lower["date"],
            errors="coerce",
            utc=True,
        )

        warnings: list[str] = []

        invalid_dates = int(lower["date"].isna().sum())

        if invalid_dates:
            warnings.append(
                f"{invalid_dates} historical rows have invalid dates."
            )

        lower["home_goals"] = pd.to_numeric(
            lower["home_goals"],
            errors="coerce",
        )

        lower["away_goals"] = pd.to_numeric(
            lower["away_goals"],
            errors="coerce",
        )

        invalid_goals = (
            lower["home_goals"].isna()
            | lower["away_goals"].isna()
            | (lower["home_goals"] < 0)
            | (lower["away_goals"] < 0)
        )

        invalid_goal_count = int(invalid_goals.sum())

        if invalid_goal_count:
            warnings.append(
                f"{invalid_goal_count} historical rows have invalid goal values."
            )

        invalid_teams = (
            lower["home_team"].isna()
            | lower["away_team"].isna()
            | (lower["home_team"].astype(str).str.strip() == "")
            | (lower["away_team"].astype(str).str.strip() == "")
        )

        invalid_team_count = int(invalid_teams.sum())

        if invalid_team_count:
            warnings.append(
                f"{invalid_team_count} historical rows have invalid team names."
            )

        valid = (
            lower["date"].notna()
            & ~invalid_goals
            & ~invalid_teams
        )

        lower = lower.loc[valid].copy()

        if lower.empty:
            raise UnifiedFixturePredictionError(
                "No valid historical matches remain after data validation."
            )

        if (
            (lower["home_goals"] % 1 != 0).any()
            or (lower["away_goals"] % 1 != 0).any()
        ):
            raise UnifiedFixturePredictionError(
                "Historical goal values must be whole numbers."
            )

        lower["home_goals"] = lower["home_goals"].astype(int)
        lower["away_goals"] = lower["away_goals"].astype(int)

        upper = lower.copy(deep=True)

        upper.columns = [
            "Date",
            "HomeTeam",
            "AwayTeam",
            "FTHG",
            "FTAG",
        ]

        return lower, upper, warnings

    @staticmethod
    def _validate_probability_dict(
        values: dict[str, Any],
        market_name: str,
    ) -> dict[str, float]:
        if not isinstance(values, dict) or not values:
            raise UnifiedFixturePredictionError(
                f"{market_name} probabilities must be a non-empty dictionary."
            )

        result: dict[str, float] = {}

        for key, value in values.items():
            try:
                probability = float(value)

            except (TypeError, ValueError) as exc:
                raise UnifiedFixturePredictionError(
                    f"{market_name} contains a non-numeric probability."
                ) from exc

            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise UnifiedFixturePredictionError(
                    f"{market_name} contains a probability outside [0, 1]."
                )

            result[str(key)] = probability

        total = sum(result.values())

        if not np.isclose(total, 1.0, atol=1e-5):
            raise UnifiedFixturePredictionError(
                f"{market_name} probabilities must sum to 1; "
                f"got {total:.8f}."
            )

        return result

    @staticmethod
    def _extract_market_probabilities(
        prediction: Any,
    ) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
        one_x_two = {
            "home_win": float(prediction.home_win_probability),
            "draw": float(prediction.draw_probability),
            "away_win": float(prediction.away_win_probability),
        }

        markets: dict[str, dict[str, float]] = {
            "1X2": UnifiedFixturePredictionEngine._validate_probability_dict(
                one_x_two,
                "1X2",
            ),
            "BTTS": UnifiedFixturePredictionEngine._validate_probability_dict(
                dict(prediction.btts_probabilities),
                "BTTS",
            ),
        }

        over_under = dict(prediction.over_under_probabilities)

        for threshold in ("1_5", "2_5", "3_5"):
            over_key = f"over_{threshold}"
            under_key = f"under_{threshold}"

            if over_key in over_under and under_key in over_under:
                markets[f"OVER_{threshold}"] = (
                    UnifiedFixturePredictionEngine._validate_probability_dict(
                        {
                            "over": over_under[over_key],
                            "under": over_under[under_key],
                        },
                        f"OVER_UNDER_{threshold}",
                    )
                )

        scorelines = {
            str(key): float(value)
            for key, value in dict(
                prediction.scoreline_probabilities
            ).items()
        }

        for value in scorelines.values():
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise UnifiedFixturePredictionError(
                    "Scoreline probabilities must be finite "
                    "and between 0 and 1."
                )

        if scorelines and sum(scorelines.values()) > 1.00001:
            raise UnifiedFixturePredictionError(
                "Scoreline probability mass cannot exceed 1."
            )

        return markets, scorelines

    def _derive_model_markets(
        self,
        model_name: str,
        scorelines: dict[str, float],
        warnings: list[str],
    ) -> DerivedFootballMarketsResult | None:
        """
        Derive markets from this model's own scoreline distribution.

        A failure here must not invalidate otherwise valid base predictions.
        """

        if not scorelines:
            warnings.append(
                f"{model_name} derived markets unavailable: "
                "no scoreline probabilities were supplied."
            )
            return None

        try:
            return self.derived_markets_engine.analyze(scorelines)

        except (
            DerivedFootballMarketsError,
            ValueError,
            TypeError,
            KeyError,
            ArithmeticError,
        ) as exc:
            warnings.append(
                f"{model_name} derived-market calculation failed: {exc}"
            )
            return None

    @staticmethod
    def _calibration_market_name(market: str) -> str:
        mapping = {
            "1X2": "1x2",
            "BTTS": "btts",
            "OVER_1_5": "over_1_5",
            "OVER_2_5": "over_2_5",
            "OVER_3_5": "over_3_5",
        }

        return mapping[market]

    def _calibrate_model_markets(
        self,
        model_name: str,
        raw_markets: dict[str, dict[str, float]],
        warnings: list[str],
    ) -> dict[str, dict[str, float]]:
        calibrator = self.calibrators_by_model.get(model_name)

        if calibrator is None:
            return {}

        calibrated_markets: dict[str, dict[str, float]] = {}

        for market, values in raw_markets.items():
            calibration_name = self._calibration_market_name(market)

            try:
                if market == "1X2":
                    probabilities = np.asarray(
                        [[
                            values["home_win"],
                            values["draw"],
                            values["away_win"],
                        ]],
                        dtype=float,
                    )

                    calibrated = calibrator.calibrate_multiclass(
                        calibration_name,
                        probabilities,
                    )[0]

                    calibrated_markets[market] = {
                        "home_win": float(calibrated[0]),
                        "draw": float(calibrated[1]),
                        "away_win": float(calibrated[2]),
                    }

                elif market == "BTTS":
                    calibrated_yes = float(
                        calibrator.calibrate_binary(
                            calibration_name,
                            np.asarray(
                                [values["yes"]],
                                dtype=float,
                            ),
                        )[0]
                    )

                    calibrated_markets[market] = {
                        "yes": calibrated_yes,
                        "no": 1.0 - calibrated_yes,
                    }

                else:
                    calibrated_over = float(
                        calibrator.calibrate_binary(
                            calibration_name,
                            np.asarray(
                                [values["over"]],
                                dtype=float,
                            ),
                        )[0]
                    )

                    calibrated_markets[market] = {
                        "over": calibrated_over,
                        "under": 1.0 - calibrated_over,
                    }

            except ProbabilityCalibrationError as exc:
                warnings.append(
                    f"{model_name} {market} was not calibrated: {exc}"
                )

            except (
                KeyError,
                TypeError,
                ValueError,
                IndexError,
            ) as exc:
                warnings.append(
                    f"{model_name} {market} calibration failed: {exc}"
                )

        return calibrated_markets

    def _get_selected_models(
        self,
    ) -> tuple[dict[str, str], list[str]]:
        if self.model_selection_result is None:
            return {}, []

        selected = getattr(
            self.model_selection_result,
            "selected_models",
            None,
        )

        if not isinstance(selected, dict):
            return {}, [
                "Model selection result has no valid selected_models dictionary."
            ]

        supported = {
            self.MODEL_POISSON,
            self.MODEL_DIXON_COLES,
        }

        normalised: dict[str, str] = {}
        warnings: list[str] = []

        for market, model_name in selected.items():
            if (
                not isinstance(market, str)
                or not isinstance(model_name, str)
            ):
                warnings.append(
                    "An invalid market/model entry was ignored "
                    "in model selection."
                )
                continue

            matching = next(
                (
                    name
                    for name in supported
                    if name.lower() == model_name.strip().lower()
                ),
                None,
            )

            if matching is None:
                warnings.append(
                    f"Selected model '{model_name}' for {market} "
                    "is not available."
                )
                continue

            normalised[market.strip().upper()] = matching

        return normalised, warnings

    def analyze(
        self,
        matches: pd.DataFrame,
        home_team: str,
        away_team: str,
        fixture_date: Any,
        news: pd.DataFrame | None = None,
    ) -> UnifiedFixturePredictionResult:

        home_team = self._validate_team_name(
            home_team,
            "home_team",
        )

        away_team = self._validate_team_name(
            away_team,
            "away_team",
        )

        if home_team.casefold() == away_team.casefold():
            raise UnifiedFixturePredictionError(
                "home_team and away_team must be different teams."
            )

        cutoff = self._parse_fixture_date(fixture_date)
        cutoff_text = cutoff.isoformat()

        lower, upper, warnings = self._normalise_historical_matches(
            matches
        )

        # Strict point-in-time rule:
        # no historical match on or after the fixture cutoff.
        lower = lower.loc[lower["date"] < cutoff].copy()
        upper = upper.loc[upper["Date"] < cutoff].copy()

        if lower.empty:
            warnings.append(
                "No valid historical matches exist before the fixture date."
            )

        fixture_analysis = None

        if not lower.empty:
            try:
                fixture_analysis = self.fixture_analysis_engine.analyze(
                    matches=lower,
                    home_team=home_team,
                    away_team=away_team,
                    fixture_date=cutoff,
                    news=news,
                )

                warnings.extend(
                    str(item)
                    for item in getattr(
                        fixture_analysis,
                        "warnings",
                        [],
                    )
                )

                if not getattr(
                    fixture_analysis,
                    "point_in_time_validated",
                    False,
                ):
                    warnings.append(
                        "Fixture analysis did not confirm "
                        "point-in-time validation."
                    )

            except (
                FixtureDeepScanError,
                ValueError,
                KeyError,
            ) as exc:
                warnings.append(
                    f"Fixture deep scan could not be completed: {exc}"
                )

        model_predictions: dict[str, ModelFixturePrediction] = {}

        model_specs = (
            (
                self.MODEL_POISSON,
                self.poisson_engine,
                PoissonPredictionError,
            ),
            (
                self.MODEL_DIXON_COLES,
                self.dixon_coles_engine,
                DixonColesPredictionError,
            ),
        )

        if not upper.empty:
            for model_name, engine, expected_error in model_specs:
                model_warnings: list[str] = []

                try:
                    prediction = engine.analyze(
                        matches=upper.copy(deep=True),
                        home_team=home_team,
                        away_team=away_team,
                        as_of_date=cutoff,
                    )

                    raw_markets, scorelines = (
                        self._extract_market_probabilities(prediction)
                    )

                    # Each model gets its own derived-market calculation.
                    derived_markets = self._derive_model_markets(
                        model_name,
                        scorelines,
                        model_warnings,
                    )

                    calibrated_markets = self._calibrate_model_markets(
                        model_name,
                        raw_markets,
                        model_warnings,
                    )

                    expected_goals = {
                        "home": float(
                            prediction.home_expected_goals
                        ),
                        "away": float(
                            prediction.away_expected_goals
                        ),
                        "total": float(
                            prediction.expected_total_goals
                        ),
                    }

                    if not all(
                        np.isfinite(value) and value >= 0
                        for value in expected_goals.values()
                    ):
                        raise UnifiedFixturePredictionError(
                            f"{model_name} returned invalid expected goals."
                        )

                    model_predictions[model_name] = ModelFixturePrediction(
                        model_name=model_name,
                        raw_market_probabilities=raw_markets,
                        raw_scoreline_probabilities=scorelines,
                        calibrated_market_probabilities=calibrated_markets,
                        expected_goals=expected_goals,
                        data_quality=dict(
                            getattr(
                                prediction,
                                "data_quality",
                                {},
                            ) or {}
                        ),
                        derived_markets=derived_markets,
                        warnings=model_warnings,
                    )

                    warnings.extend(
                        f"{model_name}: {message}"
                        for message in model_warnings
                    )

                except expected_error as exc:
                    warnings.append(
                        f"{model_name} prediction unavailable: {exc}"
                    )

                except (
                    UnifiedFixturePredictionError,
                    ProbabilityCalibrationError,
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                ) as exc:
                    warnings.append(
                        f"{model_name} prediction could not be processed: {exc}"
                    )

        else:
            warnings.append(
                "Statistical prediction engines were not run because "
                "there is no valid pre-fixture historical data."
            )

        selected_models, selection_warnings = (
            self._get_selected_models()
        )

        warnings.extend(selection_warnings)

        selected_market_probabilities: dict[
            str,
            dict[str, float],
        ] = {}

        calibrated_selected: dict[
            str,
            dict[str, float],
        ] = {}

        for market, model_name in selected_models.items():
            model_prediction = model_predictions.get(model_name)

            if model_prediction is None:
                warnings.append(
                    f"No prediction from selected model "
                    f"{model_name} for {market}."
                )
                continue

            raw_market = (
                model_prediction.raw_market_probabilities.get(market)
            )

            if raw_market is None:
                warnings.append(
                    f"Selected model {model_name} did not "
                    f"produce market {market}."
                )
                continue

            selected_market_probabilities[market] = dict(raw_market)

            calibrated_market = (
                model_prediction.calibrated_market_probabilities.get(
                    market
                )
            )

            if calibrated_market is not None:
                calibrated_selected[market] = dict(
                    calibrated_market
                )

        if model_predictions:
            status = (
                "PREDICTIONS_AVAILABLE"
                if selected_market_probabilities
                else "MODEL_PREDICTIONS_AVAILABLE_NO_SELECTION"
            )
        else:
            status = "NO_PREDICTIONS_AVAILABLE"

        if self.model_selection_result is None:
            warnings.append(
                "No historical model-selection result was supplied; "
                "all available model predictions are presented without "
                "declaring a preferred model."
            )

        if selected_market_probabilities and not calibrated_selected:
            warnings.append(
                "Selected raw probabilities are available, but no selected "
                "market has an available fitted calibration."
            )

        return UnifiedFixturePredictionResult(
            home_team=home_team,
            away_team=away_team,
            fixture_date=cutoff_text,
            fixture_analysis=fixture_analysis,
            model_predictions=model_predictions,
            selected_models=selected_models,
            selected_market_probabilities=selected_market_probabilities,
            calibrated_selected_market_probabilities=calibrated_selected,
            status=status,
            warnings=warnings,
        )
