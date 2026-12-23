
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import ceil, exp, isfinite, sqrt
from typing import Any

import numpy as np
import pandas as pd


class PoissonPredictionError(Exception):
    """Raised when Poisson match prediction cannot be completed."""


@dataclass
class PoissonPredictionResult:
    """Contains expected goals and probability estimates for one fixture."""

    home_team: str
    away_team: str

    home_expected_goals: float
    away_expected_goals: float
    expected_total_goals: float

    home_win_probability: float
    draw_probability: float
    away_win_probability: float

    over_under_probabilities: dict[str, float]
    btts_probabilities: dict[str, float]

    scoreline_probabilities: dict[str, float]
    most_likely_scoreline: str
    most_likely_scoreline_probability: float

    probability_mass_covered: float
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
            "home_win_probability": self.home_win_probability,
            "draw_probability": self.draw_probability,
            "away_win_probability": self.away_win_probability,
            "over_under_probabilities": dict(self.over_under_probabilities),
            "btts_probabilities": dict(self.btts_probabilities),
            "most_likely_scoreline": self.most_likely_scoreline,
            "most_likely_scoreline_probability": (
                self.most_likely_scoreline_probability
            ),
            "probability_mass_covered": self.probability_mass_covered,
            "data_quality": dict(self.data_quality),
            "warnings": list(self.warnings),
        }


class PoissonPredictionEngine:
    """
    Independent Poisson model using venue-specific historical performance.

    Home expected goals:
        League home average
        * home team's home attacking strength
        * away team's away defensive weakness

    Away expected goals:
        League away average
        * away team's away attacking strength
        * home team's home defensive weakness

    All predictions use independent home and away Poisson distributions.

    Supply as_of_date to exclude matches on or after the prediction date.
    """

    REQUIRED_COLUMNS = {
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
    }

    def __init__(
        self,
        max_matches: int = 20,
        minimum_matches: int = 5,
        probability_tolerance: float = 1e-12,
    ) -> None:
        if (
            isinstance(max_matches, bool)
            or not isinstance(max_matches, int)
            or max_matches <= 0
        ):
            raise PoissonPredictionError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches <= 0
        ):
            raise PoissonPredictionError(
                "minimum_matches must be a positive integer."
            )

        if minimum_matches > max_matches:
            raise PoissonPredictionError(
                "minimum_matches cannot exceed max_matches."
            )

        if (
            isinstance(probability_tolerance, bool)
            or not isinstance(probability_tolerance, (int, float))
            or not isfinite(float(probability_tolerance))
            or not 0 < probability_tolerance < 0.01
        ):
            raise PoissonPredictionError(
                "probability_tolerance must be between 0 and 0.01."
            )

        self.max_matches = max_matches
        self.minimum_matches = minimum_matches
        self.probability_tolerance = float(probability_tolerance)

    @staticmethod
    def _team_key(value: Any) -> str:
        if not isinstance(value, str):
            return ""
        return "".join(value.casefold().split())

    @staticmethod
    def _validate_team(team: str, field_name: str) -> str:
        if not isinstance(team, str) or not team.strip():
            raise PoissonPredictionError(
                f"{field_name} must be a non-empty string."
            )
        return team.strip()

    @staticmethod
    def _parse_as_of_date(
        as_of_date: str | date | datetime | pd.Timestamp | None,
    ) -> pd.Timestamp | None:
        if as_of_date is None:
            return None

        try:
            parsed = pd.to_datetime(as_of_date, utc=True, errors="raise")
        except (TypeError, ValueError) as exc:
            raise PoissonPredictionError(
                "as_of_date must be a valid date or datetime."
            ) from exc

        if pd.isna(parsed):
            raise PoissonPredictionError("as_of_date cannot be missing.")

        return pd.Timestamp(parsed)

    def _prepare_matches(
        self,
        matches: pd.DataFrame,
        as_of_date: str | date | datetime | pd.Timestamp | None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        if not isinstance(matches, pd.DataFrame):
            raise PoissonPredictionError(
                "matches must be a pandas DataFrame."
            )

        missing = self.REQUIRED_COLUMNS.difference(matches.columns)
        if missing:
            raise PoissonPredictionError(
                f"matches is missing required columns: {sorted(missing)}"
            )

        if matches.empty:
            raise PoissonPredictionError(
                "Historical matches DataFrame is empty."
            )

        data = matches.copy()
        original_count = len(data)

        data["_date"] = pd.to_datetime(
            data["Date"],
            errors="coerce",
            utc=True,
        )

        data["_home_goals"] = pd.to_numeric(
            data["FTHG"], errors="coerce"
        )
        data["_away_goals"] = pd.to_numeric(
            data["FTAG"], errors="coerce"
        )

        valid_names = (
            data["HomeTeam"].map(self._team_key).ne("")
            & data["AwayTeam"].map(self._team_key).ne("")
        )

        valid_scores = (
            data["_home_goals"].notna()
            & data["_away_goals"].notna()
            & np.isfinite(data["_home_goals"])
            & np.isfinite(data["_away_goals"])
            & data["_home_goals"].ge(0)
            & data["_away_goals"].ge(0)
            & np.isclose(data["_home_goals"] % 1, 0)
            & np.isclose(data["_away_goals"] % 1, 0)
        )

        valid = (
            data["_date"].notna()
            & valid_names
            & valid_scores
        )

        rejected_count = int((~valid).sum())
        data = data.loc[valid].copy()

        if data.empty:
            raise PoissonPredictionError(
                "No valid historical matches remain after validation."
            )

        data["_home_key"] = data["HomeTeam"].map(self._team_key)
        data["_away_key"] = data["AwayTeam"].map(self._team_key)

        before_deduplication = len(data)
        data = data.drop_duplicates(
            subset=["_date", "_home_key", "_away_key"],
            keep="last",
        )
        duplicate_count = before_deduplication - len(data)

        cutoff = self._parse_as_of_date(as_of_date)
        excluded_future_count = 0

        if cutoff is not None:
            before_cutoff = len(data)
            data = data.loc[data["_date"] < cutoff].copy()
            excluded_future_count = before_cutoff - len(data)

        if data.empty:
            raise PoissonPredictionError(
                "No valid historical matches exist before the prediction date."
            )

        data = data.sort_values("_date", ascending=False).reset_index(
            drop=True
        )

        quality = {
            "input_matches": original_count,
            "valid_matches": len(data),
            "rejected_invalid_matches": rejected_count,
            "duplicate_matches_removed": duplicate_count,
            "matches_on_or_after_cutoff_excluded": excluded_future_count,
            "prediction_cutoff_applied": cutoff is not None,
            "prediction_cutoff": (
                cutoff.isoformat() if cutoff is not None else None
            ),
        }

        return data, quality

    def _team_venue_matches(
        self,
        data: pd.DataFrame,
        team_key: str,
        venue: str,
    ) -> pd.DataFrame:
        if venue == "home":
            selected = data.loc[data["_home_key"] == team_key]
        elif venue == "away":
            selected = data.loc[data["_away_key"] == team_key]
        else:
            raise PoissonPredictionError("Unknown venue.")

        return selected.head(self.max_matches).copy()

    @staticmethod
    def _mean_or_raise(
        values: pd.Series,
        description: str,
    ) -> float:
        if values.empty:
            raise PoissonPredictionError(
                f"No historical observations available for {description}."
            )

        result = float(values.mean())

        if not isfinite(result) or result < 0:
            raise PoissonPredictionError(
                f"Invalid historical average for {description}."
            )

        return result

    @staticmethod
    def _poisson_probabilities(
        expected_goals: float,
        tolerance: float,
    ) -> np.ndarray:
        """
        Calculate Poisson probabilities using a stable recurrence.

        The array is extended until its omitted upper tail is within the
        configured tolerance. The returned probabilities are normalized
        to account for the extremely small remaining numerical tail.
        """
        if (
            not isfinite(expected_goals)
            or expected_goals < 0
            or expected_goals > 100
        ):
            raise PoissonPredictionError(
                "Expected goals must be finite and between 0 and 100."
            )

        if expected_goals == 0:
            return np.array([1.0], dtype=float)

        probabilities = [exp(-expected_goals)]
        cumulative = probabilities[0]
        goal_count = 0

        while (
            1.0 - cumulative > tolerance
            and goal_count < 200
        ):
            goal_count += 1
            next_probability = (
                probabilities[-1] * expected_goals / goal_count
            )
            probabilities.append(next_probability)
            cumulative += next_probability

        if cumulative <= 0 or not isfinite(cumulative):
            raise PoissonPredictionError(
                "Could not calculate a valid Poisson distribution."
            )

        result = np.asarray(probabilities, dtype=float)
        result /= result.sum()

        return result

    def analyze(
        self,
        matches: pd.DataFrame,
        home_team: str,
        away_team: str,
        as_of_date: str | date | datetime | pd.Timestamp | None = None,
    ) -> PoissonPredictionResult:
        """Predict one fixture using historical home and away performance."""
        home_team = self._validate_team(home_team, "home_team")
        away_team = self._validate_team(away_team, "away_team")

        home_key = self._team_key(home_team)
        away_key = self._team_key(away_team)

        if home_key == away_key:
            raise PoissonPredictionError(
                "home_team and away_team must be different teams."
            )

        data, data_quality = self._prepare_matches(matches, as_of_date)

        home_history = self._team_venue_matches(
            data, home_key, "home"
        )
        away_history = self._team_venue_matches(
            data, away_key, "away"
        )

        if len(home_history) < self.minimum_matches:
            raise PoissonPredictionError(
                f"{home_team} has only {len(home_history)} valid home "
                f"matches; at least {self.minimum_matches} are required."
            )

        if len(away_history) < self.minimum_matches:
            raise PoissonPredictionError(
                f"{away_team} has only {len(away_history)} valid away "
                f"matches; at least {self.minimum_matches} are required."
            )

        league_home_average = self._mean_or_raise(
            data["_home_goals"],
            "league home goals",
        )
        league_away_average = self._mean_or_raise(
            data["_away_goals"],
            "league away goals",
        )

        if league_home_average <= 0 or league_away_average <= 0:
            raise PoissonPredictionError(
                "League home and away goal averages must both be positive."
            )

        home_attack_average = self._mean_or_raise(
            home_history["_home_goals"],
            f"{home_team} home goals scored",
        )
        home_defense_average = self._mean_or_raise(
            home_history["_away_goals"],
            f"{home_team} home goals conceded",
        )

        away_attack_average = self._mean_or_raise(
            away_history["_away_goals"],
            f"{away_team} away goals scored",
        )
        away_defense_average = self._mean_or_raise(
            away_history["_home_goals"],
            f"{away_team} away goals conceded",
        )

        home_attack_strength = (
            home_attack_average / league_home_average
        )
        away_defensive_weakness = (
            away_defense_average / league_home_average
        )

        away_attack_strength = (
            away_attack_average / league_away_average
        )
        home_defensive_weakness = (
            home_defense_average / league_away_average
        )

        home_expected_goals = (
            league_home_average
            * home_attack_strength
            * away_defensive_weakness
        )

        away_expected_goals = (
            league_away_average
            * away_attack_strength
            * home_defensive_weakness
        )

        if (
            not isfinite(home_expected_goals)
            or not isfinite(away_expected_goals)
            or home_expected_goals > 100
            or away_expected_goals > 100
        ):
            raise PoissonPredictionError(
                "Calculated expected goals are outside the supported range."
            )

        home_distribution = self._poisson_probabilities(
            home_expected_goals,
            self.probability_tolerance,
        )
        away_distribution = self._poisson_probabilities(
            away_expected_goals,
            self.probability_tolerance,
        )

        probability_matrix = np.outer(
            home_distribution,
            away_distribution,
        )

        probability_mass_covered = float(probability_matrix.sum())

        if (
            not isfinite(probability_mass_covered)
            or probability_mass_covered <= 0
        ):
            raise PoissonPredictionError(
                "Scoreline probability distribution is invalid."
            )

        probability_matrix /= probability_mass_covered

        home_win_probability = float(
            np.tril(probability_matrix, k=-1).sum()
        )
        draw_probability = float(np.trace(probability_matrix))
        away_win_probability = float(
            np.triu(probability_matrix, k=1).sum()
        )

        scoreline_probabilities: dict[str, float] = {}

        for home_goals in range(probability_matrix.shape[0]):
            for away_goals in range(probability_matrix.shape[1]):
                scoreline = f"{home_goals}-{away_goals}"
                scoreline_probabilities[scoreline] = float(
                    probability_matrix[home_goals, away_goals]
                )

        most_likely_scoreline = max(
            scoreline_probabilities,
            key=scoreline_probabilities.get,
        )
        most_likely_scoreline_probability = (
            scoreline_probabilities[most_likely_scoreline]
        )

        total_goals = (
            np.arange(probability_matrix.shape[0])[:, None]
            + np.arange(probability_matrix.shape[1])[None, :]
        )

        over_under_probabilities: dict[str, float] = {}

        for line in (1.5, 2.5, 3.5):
            over_probability = float(
                probability_matrix[total_goals > line].sum()
            )
            under_probability = float(
                probability_matrix[total_goals < line].sum()
            )

            key = str(line).replace(".", "_")
            over_under_probabilities[f"over_{key}"] = over_probability
            over_under_probabilities[f"under_{key}"] = under_probability

        btts_yes = float(
            probability_matrix[1:, 1:].sum()
        )

        btts_probabilities = {
            "yes": btts_yes,
            "no": 1.0 - btts_yes,
        }

        warnings: list[str] = []

        if data_quality["rejected_invalid_matches"] > 0:
            warnings.append(
                "Some invalid historical rows were excluded."
            )

        if data_quality["duplicate_matches_removed"] > 0:
            warnings.append(
                "Duplicate historical fixtures were removed."
            )

        if as_of_date is None:
            warnings.append(
                "No prediction cutoff was supplied; ensure the input "
                "contains only matches available before the fixture."
            )

        data_quality.update(
            {
                "home_team_home_matches": len(home_history),
                "away_team_away_matches": len(away_history),
                "minimum_matches_required": self.minimum_matches,
                "league_home_average_goals": league_home_average,
                "league_away_average_goals": league_away_average,
                "home_team_home_scoring_average": home_attack_average,
                "home_team_home_conceding_average": home_defense_average,
                "away_team_away_scoring_average": away_attack_average,
                "away_team_away_conceding_average": away_defense_average,
                "home_attack_strength": home_attack_strength,
                "away_defensive_weakness": away_defensive_weakness,
                "away_attack_strength": away_attack_strength,
                "home_defensive_weakness": home_defensive_weakness,
                "sufficient_data": True,
            }
        )

        return PoissonPredictionResult(
            home_team=home_team,
            away_team=away_team,
            home_expected_goals=round(home_expected_goals, 6),
            away_expected_goals=round(away_expected_goals, 6),
            expected_total_goals=round(
                home_expected_goals + away_expected_goals,
                6,
            ),
            home_win_probability=home_win_probability,
            draw_probability=draw_probability,
            away_win_probability=away_win_probability,
            over_under_probabilities=over_under_probabilities,
            btts_probabilities=btts_probabilities,
            scoreline_probabilities=scoreline_probabilities,
            most_likely_scoreline=most_likely_scoreline,
            most_likely_scoreline_probability=(
                most_likely_scoreline_probability
            ),
            probability_mass_covered=probability_mass_covered,
            data_quality=data_quality,
            warnings=warnings,
        )
