
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class OpponentStrengthError(Exception):
    """Raised when opponent strength analysis cannot be completed."""


@dataclass
class OpponentStrengthResult:
    team: str
    matches_analyzed: int
    unique_opponents: int

    average_opponent_strength: float
    average_opponent_attack_strength: float
    average_opponent_defense_strength: float

    team_goals_scored: int
    team_goals_conceded: int
    avg_goals_scored: float
    avg_goals_conceded: float

    home_matches: int
    away_matches: int

    home_avg_goals_scored: float
    away_avg_goals_scored: float

    strong_opponent_matches: int
    weak_opponent_matches: int

    opponent_adjusted_performance: float
    recency_weighted_opponent_strength: float

    sufficient_data: bool
    data_quality: dict[str, Any]

    opponent_breakdown: pd.DataFrame
    matches: pd.DataFrame

    def summary(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "matches_analyzed": self.matches_analyzed,
            "unique_opponents": self.unique_opponents,
            "average_opponent_strength":
                self.average_opponent_strength,
            "average_opponent_attack_strength":
                self.average_opponent_attack_strength,
            "average_opponent_defense_strength":
                self.average_opponent_defense_strength,
            "team_goals_scored": self.team_goals_scored,
            "team_goals_conceded": self.team_goals_conceded,
            "avg_goals_scored": self.avg_goals_scored,
            "avg_goals_conceded": self.avg_goals_conceded,
            "home_matches": self.home_matches,
            "away_matches": self.away_matches,
            "home_avg_goals_scored": self.home_avg_goals_scored,
            "away_avg_goals_scored": self.away_avg_goals_scored,
            "strong_opponent_matches": self.strong_opponent_matches,
            "weak_opponent_matches": self.weak_opponent_matches,
            "opponent_adjusted_performance":
                self.opponent_adjusted_performance,
            "recency_weighted_opponent_strength":
                self.recency_weighted_opponent_strength,
            "sufficient_data": self.sufficient_data,
            "data_quality": self.data_quality,
        }


class OpponentStrengthEngine:
    """
    Evaluates the strength of opponents using historical match results.

    Important:
    For every team fixture, opponent strength is calculated using only
    matches dated strictly before that fixture. This avoids using future
    results when evaluating historical matches.

    Attack strength:
        Opponent average goals scored / historical league average.

    Defense strength:
        Historical league average / opponent average goals conceded.

    Overall strength:
        Average of attack and defense strength.

    A neutral value of 1.0 is used when no prior opponent history exists.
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
        max_matches: int = 10,
        minimum_matches: int = 3,
        recency_decay: float = 0.90,
    ) -> None:
        if (
            isinstance(max_matches, bool)
            or not isinstance(max_matches, int)
            or max_matches <= 0
        ):
            raise OpponentStrengthError(
                "max_matches must be a positive integer."
            )

        if (
            isinstance(minimum_matches, bool)
            or not isinstance(minimum_matches, int)
            or minimum_matches <= 0
        ):
            raise OpponentStrengthError(
                "minimum_matches must be a positive integer."
            )

        if minimum_matches > max_matches:
            raise OpponentStrengthError(
                "minimum_matches cannot exceed max_matches."
            )

        if (
            isinstance(recency_decay, bool)
            or not isinstance(recency_decay, (int, float))
            or not 0 < recency_decay <= 1
        ):
            raise OpponentStrengthError(
                "recency_decay must be greater than 0 and at most 1."
            )

        self.max_matches = max_matches
        self.minimum_matches = minimum_matches
        self.recency_decay = float(recency_decay)

    @staticmethod
    def _team_key(value: Any) -> str:
        if pd.isna(value):
            return ""

        return "".join(str(value).split()).casefold()

    @staticmethod
    def _safe_average(values: pd.Series) -> float:
        if len(values) == 0:
            return 0.0

        return float(values.mean())

    @staticmethod
    def _validate_scores(df: pd.DataFrame) -> pd.DataFrame:
        for column in ("FTHG", "FTAG"):
            numeric = pd.to_numeric(
                df[column],
                errors="coerce",
            )

            if numeric.isna().any():
                raise OpponentStrengthError(
                    f"Invalid score values in {column}."
                )

            values = numeric.to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise OpponentStrengthError(
                    f"Non-finite score values in {column}."
                )

            if (numeric < 0).any():
                raise OpponentStrengthError(
                    f"Negative score values in {column}."
                )

            if (numeric % 1 != 0).any():
                raise OpponentStrengthError(
                    f"Score values in {column} must be integers."
                )

            df[column] = numeric.astype(int)

        return df

    def _calculate_historical_strength(
        self,
        history: pd.DataFrame,
        opponent_key: str,
    ) -> dict[str, float | int]:
        """
        Calculate opponent strength from matches before the target fixture.

        Each historical match contributes one goals-for and one
        goals-against observation for each participating team.
        """

        if history.empty:
            return {
                "historical_matches": 0,
                "attack_strength": 1.0,
                "defense_strength": 1.0,
                "overall_strength": 1.0,
            }

        home_mask = history["_home_key"] == opponent_key
        away_mask = history["_away_key"] == opponent_key

        opponent_matches = history[home_mask | away_mask]

        if opponent_matches.empty:
            return {
                "historical_matches": 0,
                "attack_strength": 1.0,
                "defense_strength": 1.0,
                "overall_strength": 1.0,
            }

        goals_for = np.where(
            home_mask.loc[opponent_matches.index],
            opponent_matches["FTHG"],
            opponent_matches["FTAG"],
        )

        goals_against = np.where(
            home_mask.loc[opponent_matches.index],
            opponent_matches["FTAG"],
            opponent_matches["FTHG"],
        )

        opponent_avg_scored = float(np.mean(goals_for))
        opponent_avg_conceded = float(np.mean(goals_against))

        # Average goals per team per match in the available league history.
        league_average = float(
            (
                history["FTHG"].sum()
                + history["FTAG"].sum()
            )
            / (2 * len(history))
        )

        if league_average <= 0:
            league_average = 1.0

        attack_strength = opponent_avg_scored / league_average

        if opponent_avg_conceded <= 0:
            defense_strength = 3.0
        else:
            defense_strength = (
                league_average / opponent_avg_conceded
            )

        # Prevent extreme values from dominating the model.
        attack_strength = float(
            np.clip(attack_strength, 0.0, 3.0)
        )
        defense_strength = float(
            np.clip(defense_strength, 0.0, 3.0)
        )

        overall_strength = (
            attack_strength + defense_strength
        ) / 2.0

        return {
            "historical_matches": len(opponent_matches),
            "attack_strength": attack_strength,
            "defense_strength": defense_strength,
            "overall_strength": float(overall_strength),
        }

    def analyze(
        self,
        data: pd.DataFrame,
        team: str,
    ) -> OpponentStrengthResult:
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise OpponentStrengthError(
                "Input data must be a non-empty DataFrame."
            )

        if not isinstance(team, str) or not team.strip():
            raise OpponentStrengthError(
                "A valid team name must be provided."
            )

        missing = self.REQUIRED_COLUMNS.difference(data.columns)

        if missing:
            raise OpponentStrengthError(
                f"Missing required columns: {sorted(missing)}"
            )

        df = data.copy()

        # Normalize team names for reliable matching.
        df["_home_key"] = df["HomeTeam"].apply(self._team_key)
        df["_away_key"] = df["AwayTeam"].apply(self._team_key)

        if (df["_home_key"] == "").any() or (
            df["_away_key"] == ""
        ).any():
            raise OpponentStrengthError(
                "Match data contains missing or invalid team names."
            )

        if (df["_home_key"] == df["_away_key"]).any():
            raise OpponentStrengthError(
                "A team cannot play against itself."
            )

        # Validate dates.
        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce",
            utc=True,
        )

        if df["Date"].isna().any():
            raise OpponentStrengthError(
                "Match data contains invalid dates."
            )

        # Validate scores throughout the dataset because it is used
        # to establish historical opponent strength.
        df = self._validate_scores(df)

        # Remove duplicate fixtures.
        duplicate_columns = [
            "Date",
            "_home_key",
            "_away_key",
        ]

        original_count = len(df)

        df = df.drop_duplicates(
            subset=duplicate_columns,
            keep="first",
        ).copy()

        duplicates_removed = original_count - len(df)

        team_key = self._team_key(team)

        team_matches = df[
            (df["_home_key"] == team_key)
            | (df["_away_key"] == team_key)
        ].copy()

        if team_matches.empty:
            raise OpponentStrengthError(
                f"No matches found for team: {team}"
            )

        team_matches = team_matches.sort_values(
            "Date",
            ascending=False,
            kind="stable",
        ).head(self.max_matches).copy()

        # Orient each match from the target team's perspective.
        is_home = team_matches["_home_key"] == team_key

        team_matches["opponent"] = np.where(
            is_home,
            team_matches["AwayTeam"],
            team_matches["HomeTeam"],
        )

        team_matches["opponent_key"] = np.where(
            is_home,
            team_matches["_away_key"],
            team_matches["_home_key"],
        )

        team_matches["team_goals_scored"] = np.where(
            is_home,
            team_matches["FTHG"],
            team_matches["FTAG"],
        ).astype(int)

        team_matches["team_goals_conceded"] = np.where(
            is_home,
            team_matches["FTAG"],
            team_matches["FTHG"],
        ).astype(int)

        team_matches["venue"] = np.where(
            is_home,
            "home",
            "away",
        )

        breakdown_rows = []

        # Calculate historical strength separately for every fixture.
        for _, match in team_matches.iterrows():
            opponent_key = match["opponent_key"]
            fixture_date = match["Date"]

            # Strictly earlier dates only. Same-day matches are excluded.
            history = df[df["Date"] < fixture_date].copy()

            strength = self._calculate_historical_strength(
                history,
                opponent_key,
            )

            breakdown_rows.append(
                {
                    "date": fixture_date,
                    "opponent": match["opponent"],
                    "historical_matches":
                        strength["historical_matches"],
                    "opponent_attack_strength":
                        strength["attack_strength"],
                    "opponent_defense_strength":
                        strength["defense_strength"],
                    "opponent_strength":
                        strength["overall_strength"],
                    "team_goals_scored":
                        int(match["team_goals_scored"]),
                    "team_goals_conceded":
                        int(match["team_goals_conceded"]),
                    "venue": match["venue"],
                }
            )

        breakdown = pd.DataFrame(breakdown_rows)

        # Attach the opponent strength measurements to each fixture.
        team_matches = team_matches.reset_index(drop=True)

        team_matches["opponent_attack_strength"] = (
            breakdown["opponent_attack_strength"].to_numpy()
        )

        team_matches["opponent_defense_strength"] = (
            breakdown["opponent_defense_strength"].to_numpy()
        )

        team_matches["opponent_strength"] = (
            breakdown["opponent_strength"].to_numpy()
        )

        scored = team_matches["team_goals_scored"]
        conceded = team_matches["team_goals_conceded"]

        opponent_strength = team_matches["opponent_strength"]
        opponent_attack = team_matches["opponent_attack_strength"]
        opponent_defense = team_matches["opponent_defense_strength"]

        count = len(team_matches)

        home_data = team_matches[
            team_matches["venue"] == "home"
        ]

        away_data = team_matches[
            team_matches["venue"] == "away"
        ]

        # Opponent-adjusted performance:
        # scoring against a strong defence is more difficult;
        # conceding against a strong attack is more understandable.
        adjusted_scoring = (
            scored / opponent_defense.clip(lower=0.25)
        )

        adjusted_conceding = (
            conceded / opponent_attack.clip(lower=0.25)
        )

        adjusted_performance = (
            adjusted_scoring - adjusted_conceding
        )

        # Newest fixture receives the greatest recency weight.
        weights = np.array(
            [
                self.recency_decay ** index
                for index in range(count)
            ],
            dtype=float,
        )

        weights /= weights.sum()

        weighted_strength = float(
            np.average(
                opponent_strength.to_numpy(dtype=float),
                weights=weights,
            )
        )

        average_strength = float(opponent_strength.mean())

        average_attack_strength = float(
            opponent_attack.mean()
        )

        average_defense_strength = float(
            opponent_defense.mean()
        )

        sufficient_data = count >= self.minimum_matches

        # Strong and weak thresholds are relative to neutral strength 1.0.
        strong_count = int(
            (opponent_strength >= 1.05).sum()
        )

        weak_count = int(
            (opponent_strength <= 0.95).sum()
        )

        unique_opponents = int(
            team_matches["opponent_key"].nunique()
        )

        data_quality = {
            "source_matches": original_count,
            "duplicates_removed": duplicates_removed,
            "matches_analyzed": count,
            "unique_opponents": unique_opponents,
            "minimum_matches_required": self.minimum_matches,
            "max_matches_configured": self.max_matches,
            "sufficient_data": sufficient_data,
            "dates_valid": True,
            "scores_valid": True,
            "future_results_excluded": True,
            "neutral_fallback_used": bool(
                (breakdown["historical_matches"] == 0).any()
            ),
        }

        # Remove internal columns from the returned match data.
        output_matches = team_matches.drop(
            columns=["_home_key", "_away_key"],
            errors="ignore",
        ).reset_index(drop=True)

        return OpponentStrengthResult(
            team=team.strip(),
            matches_analyzed=count,
            unique_opponents=unique_opponents,

            average_opponent_strength=average_strength,
            average_opponent_attack_strength=(
                average_attack_strength
            ),
            average_opponent_defense_strength=(
                average_defense_strength
            ),

            team_goals_scored=int(scored.sum()),
            team_goals_conceded=int(conceded.sum()),
            avg_goals_scored=float(scored.mean()),
            avg_goals_conceded=float(conceded.mean()),

            home_matches=len(home_data),
            away_matches=len(away_data),

            home_avg_goals_scored=self._safe_average(
                home_data["team_goals_scored"]
            ),
            away_avg_goals_scored=self._safe_average(
                away_data["team_goals_scored"]
            ),

            strong_opponent_matches=strong_count,
            weak_opponent_matches=weak_count,

            opponent_adjusted_performance=float(
                adjusted_performance.mean()
            ),
            recency_weighted_opponent_strength=weighted_strength,

            sufficient_data=sufficient_data,
            data_quality=data_quality,

            opponent_breakdown=breakdown.reset_index(drop=True),
            matches=output_matches,
        )
