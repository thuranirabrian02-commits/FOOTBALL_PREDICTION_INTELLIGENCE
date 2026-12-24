
from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PredictionHistoryError(Exception):
    """Raised when prediction history operations fail."""


@dataclass
class PredictionHistoryRecord:
    """Represents a stored prediction and its settlement, if available."""

    prediction_id: str
    fixture_id: str | None
    fixture_date: str
    league: str
    home_team: str
    away_team: str
    prediction_at: str
    model_name: str
    model_version: str
    prediction: dict[str, Any]
    market_probabilities: dict[str, dict[str, float]]
    actual_outcome: dict[str, Any] | None

    def summary(self) -> dict[str, Any]:
        return asdict(self)


class PredictionHistoryEngine:
    """
    Stores immutable pre-match predictions and separately records outcomes.

    Predictions are never updated after insertion. Actual outcomes are stored
    in a separate table and linked to their original prediction.

    The engine can share a SQLite database with DataStorageEngine.
    """

    def __init__(self, database_path: str):
        self.database_path = Path(database_path)

        try:
            self.database_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            self.initialize_database()
        except (OSError, sqlite3.Error) as exc:
            raise PredictionHistoryError(
                f"Could not initialize prediction history database: {exc}"
            ) from exc

    def _connect(self) -> sqlite3.Connection:
        try:
            connection = sqlite3.connect(
                str(self.database_path),
                timeout=30,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            return connection
        except sqlite3.Error as exc:
            raise PredictionHistoryError(
                f"Database connection failed: {exc}"
            ) from exc

    def initialize_database(self) -> None:
        """Create prediction history tables and indexes."""

        try:
            with self._connect() as connection:
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS prediction_history (
                        prediction_id TEXT PRIMARY KEY,
                        fixture_id TEXT,
                        fixture_date TEXT NOT NULL,
                        league TEXT NOT NULL DEFAULT '',
                        home_team TEXT NOT NULL,
                        away_team TEXT NOT NULL,
                        prediction_at TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        prediction_json TEXT NOT NULL,
                        market_probabilities_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        UNIQUE(
                            fixture_date,
                            league,
                            home_team,
                            away_team,
                            prediction_at,
                            model_name,
                            model_version
                        )
                    )
                """)

                connection.execute("""
                    CREATE TABLE IF NOT EXISTS prediction_outcomes (
                        prediction_id TEXT PRIMARY KEY,
                        home_goals INTEGER NOT NULL,
                        away_goals INTEGER NOT NULL,
                        completed_at TEXT NOT NULL,
                        market_outcomes_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        FOREIGN KEY(prediction_id)
                            REFERENCES prediction_history(prediction_id)
                            ON DELETE RESTRICT,
                        CHECK(home_goals >= 0),
                        CHECK(away_goals >= 0)
                    )
                """)

                connection.execute("""
                    CREATE TABLE IF NOT EXISTS prediction_market_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        prediction_id TEXT NOT NULL,
                        market TEXT NOT NULL,
                        selection TEXT NOT NULL,
                        probability REAL NOT NULL,
                        FOREIGN KEY(prediction_id)
                            REFERENCES prediction_history(prediction_id)
                            ON DELETE RESTRICT,
                        UNIQUE(prediction_id, market, selection),
                        CHECK(probability >= 0 AND probability <= 1)
                    )
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS idx_prediction_fixture_date
                    ON prediction_history(fixture_date)
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS idx_prediction_model
                    ON prediction_history(model_name, model_version)
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS idx_prediction_created
                    ON prediction_history(prediction_at)
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS idx_prediction_market
                    ON prediction_market_history(market, selection)
                """)

        except sqlite3.Error as exc:
            raise PredictionHistoryError(
                f"Could not create prediction history tables: {exc}"
            ) from exc

    @staticmethod
    def _parse_timestamp(
        value: Any,
        field_name: str,
    ) -> datetime:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(
                    value.replace("Z", "+00:00")
                )
            except ValueError as exc:
                raise PredictionHistoryError(
                    f"{field_name} must be a valid ISO date/time."
                ) from exc
        else:
            raise PredictionHistoryError(
                f"{field_name} must be a datetime or ISO date/time string."
            )

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _serialize(value: Any) -> str:
        def convert(item: Any) -> Any:
            if hasattr(item, "item"):
                try:
                    return item.item()
                except (ValueError, TypeError):
                    pass

            if isinstance(item, datetime):
                return item.isoformat()

            if is_dataclass(item):
                return asdict(item)

            raise TypeError(
                f"Unsupported value for JSON serialization: {type(item).__name__}"
            )

        try:
            return json.dumps(
                value,
                ensure_ascii=False,
                default=convert,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise PredictionHistoryError(
                f"Could not serialize prediction data: {exc}"
            ) from exc

    @staticmethod
    def _validate_name(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PredictionHistoryError(
                f"{field_name} must be a non-empty string."
            )
        return value.strip()

    @classmethod
    def _extract_prediction(
        cls,
        prediction: Any,
    ) -> dict[str, Any]:
        if hasattr(prediction, "summary") and callable(prediction.summary):
            result = prediction.summary()
        elif is_dataclass(prediction):
            result = asdict(prediction)
        elif isinstance(prediction, dict):
            result = dict(prediction)
        else:
            raise PredictionHistoryError(
                "prediction must be a dictionary, dataclass, "
                "or object with a summary() method."
            )

        if not isinstance(result, dict) or not result:
            raise PredictionHistoryError(
                "Prediction summary must be a non-empty dictionary."
            )

        return result

    @classmethod
    def _validate_market_probabilities(
        cls,
        market_probabilities: dict[str, dict[str, float]] | None,
    ) -> dict[str, dict[str, float]]:
        if market_probabilities is None:
            return {}

        if not isinstance(market_probabilities, dict):
            raise PredictionHistoryError(
                "market_probabilities must be a dictionary."
            )

        cleaned: dict[str, dict[str, float]] = {}

        for market, selections in market_probabilities.items():
            market_name = cls._validate_name(market, "Market")

            if not isinstance(selections, dict) or not selections:
                raise PredictionHistoryError(
                    f"Selections for market '{market_name}' must be a non-empty dictionary."
                )

            cleaned_selections: dict[str, float] = {}

            for selection, probability in selections.items():
                selection_name = cls._validate_name(
                    selection,
                    "Selection",
                )

                try:
                    numeric_probability = float(probability)
                except (TypeError, ValueError) as exc:
                    raise PredictionHistoryError(
                        "Market probabilities must be numeric."
                    ) from exc

                if (
                    not 0.0 <= numeric_probability <= 1.0
                    or not __import__("math").isfinite(numeric_probability)
                ):
                    raise PredictionHistoryError(
                        "Market probabilities must be finite and between 0 and 1."
                    )

                cleaned_selections[selection_name] = numeric_probability

            cleaned[market_name] = cleaned_selections

        return cleaned

    def record_prediction(
        self,
        fixture_date: str | datetime,
        home_team: str,
        away_team: str,
        model_name: str,
        model_version: str,
        prediction: Any,
        prediction_at: str | datetime,
        league: str = "",
        fixture_id: str | None = None,
        market_probabilities: dict[str, dict[str, float]] | None = None,
    ) -> str:
        """
        Save one immutable prediction.

        prediction may be a Poisson/Dixon-Coles result object, a dataclass,
        or a dictionary.

        Returns the generated prediction_id.
        """

        home_team = self._validate_name(home_team, "home_team")
        away_team = self._validate_name(away_team, "away_team")
        model_name = self._validate_name(model_name, "model_name")
        model_version = self._validate_name(model_version, "model_version")

        if home_team.casefold() == away_team.casefold():
            raise PredictionHistoryError(
                "Home and away teams must be different."
            )

        if not isinstance(league, str):
            raise PredictionHistoryError("league must be a string.")

        if fixture_id is not None:
            fixture_id = self._validate_name(
                fixture_id,
                "fixture_id",
            )

        event_time = self._parse_timestamp(
            fixture_date,
            "fixture_date",
        )
        predicted_at = self._parse_timestamp(
            prediction_at,
            "prediction_at",
        )

        if predicted_at >= event_time:
            raise PredictionHistoryError(
                "Prediction must be recorded before the fixture start time."
            )

        prediction_data = self._extract_prediction(prediction)

        # Protect against a prediction object belonging to another fixture.
        predicted_home = prediction_data.get("home_team")
        predicted_away = prediction_data.get("away_team")

        if (
            predicted_home is not None
            and str(predicted_home).strip().casefold() != home_team.casefold()
        ):
            raise PredictionHistoryError(
                "Prediction home team does not match the fixture."
            )

        if (
            predicted_away is not None
            and str(predicted_away).strip().casefold() != away_team.casefold()
        ):
            raise PredictionHistoryError(
                "Prediction away team does not match the fixture."
            )

        markets = self._validate_market_probabilities(
            market_probabilities
        )

        prediction_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()

        values = (
            prediction_id,
            fixture_id,
            event_time.isoformat(),
            league.strip(),
            home_team,
            away_team,
            predicted_at.isoformat(),
            model_name,
            model_version,
            self._serialize(prediction_data),
            self._serialize(markets),
            created_at,
        )

        try:
            with self._connect() as connection:
                connection.execute("""
                    INSERT INTO prediction_history (
                        prediction_id,
                        fixture_id,
                        fixture_date,
                        league,
                        home_team,
                        away_team,
                        prediction_at,
                        model_name,
                        model_version,
                        prediction_json,
                        market_probabilities_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, values)

                for market, selections in markets.items():
                    for selection, probability in selections.items():
                        connection.execute("""
                            INSERT INTO prediction_market_history (
                                prediction_id,
                                market,
                                selection,
                                probability
                            )
                            VALUES (?, ?, ?, ?)
                        """, (
                            prediction_id,
                            market,
                            selection,
                            probability,
                        ))

        except sqlite3.IntegrityError as exc:
            raise PredictionHistoryError(
                "Duplicate prediction or database integrity violation. "
                "The original prediction was not overwritten."
            ) from exc
        except sqlite3.Error as exc:
            raise PredictionHistoryError(
                f"Could not record prediction: {exc}"
            ) from exc

        return prediction_id

    def record_outcome(
        self,
        prediction_id: str,
        home_goals: int,
        away_goals: int,
        completed_at: str | datetime,
        market_outcomes: dict[str, dict[str, int]] | None = None,
    ) -> None:
        """
        Attach the final result to an existing prediction.

        market_outcomes example:
        {
            "1x2": {"home": 1, "draw": 0, "away": 0},
            "btts": {"yes": 1, "no": 0}
        }

        Outcome values must be 0 or 1.
        """

        prediction_id = self._validate_name(
            prediction_id,
            "prediction_id",
        )

        if (
            not isinstance(home_goals, int)
            or isinstance(home_goals, bool)
            or home_goals < 0
            or not isinstance(away_goals, int)
            or isinstance(away_goals, bool)
            or away_goals < 0
        ):
            raise PredictionHistoryError(
                "Goals must be non-negative integers."
            )

        completion_time = self._parse_timestamp(
            completed_at,
            "completed_at",
        )

        if market_outcomes is None:
            market_outcomes = {}

        if not isinstance(market_outcomes, dict):
            raise PredictionHistoryError(
                "market_outcomes must be a dictionary."
            )

        cleaned_outcomes: dict[str, dict[str, int]] = {}

        for market, selections in market_outcomes.items():
            market_name = self._validate_name(market, "Market")

            if not isinstance(selections, dict):
                raise PredictionHistoryError(
                    "Market outcomes must contain selection dictionaries."
                )

            cleaned_selections = {}

            for selection, outcome in selections.items():
                selection_name = self._validate_name(
                    selection,
                    "Selection",
                )

                if (
                    not isinstance(outcome, int)
                    or isinstance(outcome, bool)
                    or outcome not in (0, 1)
                ):
                    raise PredictionHistoryError(
                        "Market outcomes must be encoded as 0 or 1."
                    )

                cleaned_selections[selection_name] = outcome

            cleaned_outcomes[market_name] = cleaned_selections

        created_at = datetime.now(timezone.utc).isoformat()

        try:
            with self._connect() as connection:
                prediction = connection.execute("""
                    SELECT fixture_date
                    FROM prediction_history
                    WHERE prediction_id = ?
                """, (prediction_id,)).fetchone()

                if prediction is None:
                    raise PredictionHistoryError(
                        "Prediction ID does not exist."
                    )

                event_time = self._parse_timestamp(
                    prediction["fixture_date"],
                    "fixture_date",
                )

                if completion_time < event_time:
                    raise PredictionHistoryError(
                        "A fixture cannot be marked completed before its scheduled start."
                    )

                connection.execute("""
                    INSERT INTO prediction_outcomes (
                        prediction_id,
                        home_goals,
                        away_goals,
                        completed_at,
                        market_outcomes_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    prediction_id,
                    home_goals,
                    away_goals,
                    completion_time.isoformat(),
                    self._serialize(cleaned_outcomes),
                    created_at,
                ))

        except PredictionHistoryError:
            raise
        except sqlite3.IntegrityError as exc:
            raise PredictionHistoryError(
                "An outcome has already been recorded for this prediction. "
                "Existing outcomes cannot be overwritten."
            ) from exc
        except sqlite3.Error as exc:
            raise PredictionHistoryError(
                f"Could not record prediction outcome: {exc}"
            ) from exc

    def get_prediction(
        self,
        prediction_id: str,
    ) -> dict[str, Any] | None:
        """Retrieve one prediction, including its outcome if settled."""

        prediction_id = self._validate_name(
            prediction_id,
            "prediction_id",
        )

        try:
            with self._connect() as connection:
                row = connection.execute("""
                    SELECT
                        p.*,
                        o.home_goals,
                        o.away_goals,
                        o.completed_at,
                        o.market_outcomes_json
                    FROM prediction_history p
                    LEFT JOIN prediction_outcomes o
                        ON p.prediction_id = o.prediction_id
                    WHERE p.prediction_id = ?
                """, (prediction_id,)).fetchone()

            if row is None:
                return None

            result = dict(row)

            result["prediction"] = json.loads(
                result.pop("prediction_json")
            )
            result["market_probabilities"] = json.loads(
                result.pop("market_probabilities_json")
            )

            market_outcomes_json = result.pop(
                "market_outcomes_json"
            )

            if market_outcomes_json is None:
                result["actual_outcome"] = None
            else:
                result["actual_outcome"] = {
                    "home_goals": result["home_goals"],
                    "away_goals": result["away_goals"],
                    "completed_at": result["completed_at"],
                    "market_outcomes": json.loads(
                        market_outcomes_json
                    ),
                }

            return result

        except sqlite3.Error as exc:
            raise PredictionHistoryError(
                f"Could not retrieve prediction: {exc}"
            ) from exc

    def get_predictions(
        self,
        as_of_date: str | datetime | None = None,
        model_name: str | None = None,
        settled_only: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Retrieve predictions chronologically.

        as_of_date filters prediction timestamps, not fixture dates.
        """

        conditions = []
        parameters: list[Any] = []

        if as_of_date is not None:
            cutoff = self._parse_timestamp(
                as_of_date,
                "as_of_date",
            )
            conditions.append("p.prediction_at < ?")
            parameters.append(cutoff.isoformat())

        if model_name is not None:
            model_name = self._validate_name(
                model_name,
                "model_name",
            )
            conditions.append("p.model_name = ?")
            parameters.append(model_name)

        if settled_only:
            conditions.append("o.prediction_id IS NOT NULL")

        query = """
            SELECT p.prediction_id
            FROM prediction_history p
            LEFT JOIN prediction_outcomes o
                ON p.prediction_id = o.prediction_id
        """

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY p.prediction_at, p.prediction_id"

        try:
            with self._connect() as connection:
                rows = connection.execute(
                    query,
                    parameters,
                ).fetchall()

            records = []

            for row in rows:
                record = self.get_prediction(row["prediction_id"])
                if record is not None:
                    records.append(record)

            return records

        except sqlite3.Error as exc:
            raise PredictionHistoryError(
                f"Could not retrieve prediction history: {exc}"
            ) from exc

    def get_record_counts(self) -> dict[str, int]:
        """Return counts for all prediction history tables."""

        tables = (
            "prediction_history",
            "prediction_market_history",
            "prediction_outcomes",
        )

        try:
            with self._connect() as connection:
                return {
                    table: int(
                        connection.execute(
                            f"SELECT COUNT(*) FROM {table}"
                        ).fetchone()[0]
                    )
                    for table in tables
                }

        except sqlite3.Error as exc:
            raise PredictionHistoryError(
                f"Could not retrieve prediction history counts: {exc}"
            ) from exc
