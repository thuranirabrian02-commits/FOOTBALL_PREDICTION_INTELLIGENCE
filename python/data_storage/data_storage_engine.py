
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


class DataStorageError(Exception):
    """Raised when football data storage operations fail."""


class DataStorageEngine:
    """Stores and retrieves football data using a local SQLite database."""

    HISTORICAL_REQUIRED = {
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    }

    FIXTURE_REQUIRED = {
        "date",
        "home_team",
        "away_team",
    }

    ODDS_REQUIRED = {
        "fixture_date",
        "home_team",
        "away_team",
        "market",
        "selection",
        "odds",
        "collected_at",
    }

    def __init__(self, database_path: str):
        self.database_path = Path(database_path)

        try:
            self.database_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            self.initialize_database()
        except (OSError, sqlite3.Error) as exc:
            raise DataStorageError(
                f"Could not initialize database: {exc}"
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
            raise DataStorageError(
                f"Database connection failed: {exc}"
            ) from exc

    def initialize_database(self) -> None:
        """Create all required database tables and indexes."""

        try:
            with self._connect() as connection:
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS historical_matches (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        date TEXT NOT NULL,
                        league TEXT NOT NULL DEFAULT '',
                        season TEXT NOT NULL DEFAULT '',
                        home_team TEXT NOT NULL,
                        away_team TEXT NOT NULL,
                        home_goals INTEGER NOT NULL,
                        away_goals INTEGER NOT NULL,
                        full_time_result TEXT,
                        data_json TEXT NOT NULL DEFAULT '{}',
                        UNIQUE(date, league, home_team, away_team)
                    )
                """)

                connection.execute("""
                    CREATE TABLE IF NOT EXISTS fixtures (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        fixture_id TEXT,
                        date TEXT NOT NULL,
                        kickoff_time TEXT NOT NULL DEFAULT '',
                        league TEXT NOT NULL DEFAULT '',
                        home_team TEXT NOT NULL,
                        away_team TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT '',
                        data_json TEXT NOT NULL DEFAULT '{}',
                        UNIQUE(date, league, home_team, away_team, kickoff_time)
                    )
                """)

                connection.execute("""
                    CREATE TABLE IF NOT EXISTS odds (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        fixture_date TEXT NOT NULL,
                        league TEXT NOT NULL DEFAULT '',
                        home_team TEXT NOT NULL,
                        away_team TEXT NOT NULL,
                        market TEXT NOT NULL,
                        selection TEXT NOT NULL,
                        odds REAL NOT NULL,
                        bookmaker TEXT NOT NULL DEFAULT '',
                        source TEXT NOT NULL DEFAULT '',
                        collected_at TEXT NOT NULL,
                        data_json TEXT NOT NULL DEFAULT '{}',
                        UNIQUE(
                            fixture_date,
                            league,
                            home_team,
                            away_team,
                            market,
                            selection,
                            bookmaker,
                            collected_at
                        )
                    )
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS idx_historical_teams
                    ON historical_matches(home_team, away_team)
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS idx_historical_date
                    ON historical_matches(date)
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS idx_fixtures_date
                    ON fixtures(date)
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS idx_odds_market
                    ON odds(market, selection)
                """)

        except sqlite3.Error as exc:
            raise DataStorageError(
                f"Database initialization failed: {exc}"
            ) from exc

    @staticmethod
    def _validate_dataframe(
        data: pd.DataFrame,
        required_columns: set[str],
        dataset_name: str,
    ) -> None:
        if not isinstance(data, pd.DataFrame):
            raise DataStorageError(
                f"{dataset_name} data must be a pandas DataFrame."
            )

        missing = required_columns - set(data.columns)

        if missing:
            raise DataStorageError(
                f"{dataset_name} data is missing columns: "
                f"{sorted(missing)}"
            )

    @staticmethod
    def _clean_value(value: Any) -> Any:
        if value is None:
            return None

        if pd.isna(value):
            return None

        if hasattr(value, "isoformat"):
            return value.isoformat()

        if hasattr(value, "item"):
            try:
                return value.item()
            except (ValueError, TypeError):
                pass

        return value

    @classmethod
    def _serialize_record(cls, record: dict) -> str:
        import json

        cleaned = {
            str(key): cls._clean_value(value)
            for key, value in record.items()
        }

        return json.dumps(
            cleaned,
            ensure_ascii=False,
            default=str,
        )

    @classmethod
    def _prepare_records(
        cls,
        data: pd.DataFrame,
    ) -> list[dict]:
        records = []

        for record in data.to_dict(orient="records"):
            records.append({
                key: cls._clean_value(value)
                for key, value in record.items()
            })

        return records

    def store_historical_matches(
        self,
        data: pd.DataFrame,
    ) -> dict[str, int]:
        self._validate_dataframe(
            data,
            self.HISTORICAL_REQUIRED,
            "Historical",
        )

        inserted = 0
        duplicates = 0

        try:
            with self._connect() as connection:
                for record in self._prepare_records(data):
                    league = record.get("league") or ""
                    season = record.get("season") or ""

                    values = (
                        str(record["date"]),
                        str(league),
                        str(season),
                        str(record["home_team"]).strip(),
                        str(record["away_team"]).strip(),
                        int(record["home_goals"]),
                        int(record["away_goals"]),
                        record.get("full_time_result"),
                        self._serialize_record(record),
                    )

                    cursor = connection.execute("""
                        INSERT OR IGNORE INTO historical_matches (
                            date, league, season, home_team,
                            away_team, home_goals, away_goals,
                            full_time_result, data_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, values)

                    if cursor.rowcount:
                        inserted += 1
                    else:
                        duplicates += 1

        except (sqlite3.Error, ValueError, TypeError, KeyError) as exc:
            raise DataStorageError(
                f"Could not store historical matches: {exc}"
            ) from exc

        return {
            "inserted": inserted,
            "duplicates": duplicates,
        }

    def store_fixtures(
        self,
        data: pd.DataFrame,
    ) -> dict[str, int]:
        self._validate_dataframe(
            data,
            self.FIXTURE_REQUIRED,
            "Fixture",
        )

        inserted = 0
        duplicates = 0

        try:
            with self._connect() as connection:
                for record in self._prepare_records(data):
                    values = (
                        record.get("fixture_id"),
                        str(record["date"]),
                        str(record.get("kickoff_time") or ""),
                        str(record.get("league") or ""),
                        str(record["home_team"]).strip(),
                        str(record["away_team"]).strip(),
                        str(record.get("status") or ""),
                        self._serialize_record(record),
                    )

                    cursor = connection.execute("""
                        INSERT OR IGNORE INTO fixtures (
                            fixture_id, date, kickoff_time,
                            league, home_team, away_team,
                            status, data_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, values)

                    if cursor.rowcount:
                        inserted += 1
                    else:
                        duplicates += 1

        except (sqlite3.Error, ValueError, TypeError, KeyError) as exc:
            raise DataStorageError(
                f"Could not store fixtures: {exc}"
            ) from exc

        return {
            "inserted": inserted,
            "duplicates": duplicates,
        }

    def store_odds(
        self,
        data: pd.DataFrame,
    ) -> dict[str, int]:
        self._validate_dataframe(
            data,
            self.ODDS_REQUIRED,
            "Odds",
        )

        inserted = 0
        duplicates = 0

        try:
            with self._connect() as connection:
                for record in self._prepare_records(data):
                    values = (
                        str(record["fixture_date"]),
                        str(record.get("league") or ""),
                        str(record["home_team"]).strip(),
                        str(record["away_team"]).strip(),
                        str(record["market"]).strip(),
                        str(record["selection"]).strip(),
                        float(record["odds"]),
                        str(record.get("bookmaker") or ""),
                        str(record.get("source") or ""),
                        str(record["collected_at"]),
                        self._serialize_record(record),
                    )

                    cursor = connection.execute("""
                        INSERT OR IGNORE INTO odds (
                            fixture_date, league, home_team,
                            away_team, market, selection, odds,
                            bookmaker, source, collected_at, data_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, values)

                    if cursor.rowcount:
                        inserted += 1
                    else:
                        duplicates += 1

        except (sqlite3.Error, ValueError, TypeError, KeyError) as exc:
            raise DataStorageError(
                f"Could not store odds: {exc}"
            ) from exc

        return {
            "inserted": inserted,
            "duplicates": duplicates,
        }

    def _retrieve(
        self,
        table: str,
        conditions: list[tuple[str, Any]] | None = None,
    ) -> pd.DataFrame:
        allowed_tables = {
            "historical_matches",
            "fixtures",
            "odds",
        }

        if table not in allowed_tables:
            raise DataStorageError("Unsupported database table.")

        query = f"SELECT * FROM {table}"
        parameters = []

        if conditions:
            clauses = []

            for column, value in conditions:
                clauses.append(f"{column} = ?")
                parameters.append(value)

            query += " WHERE " + " AND ".join(clauses)

        query += " ORDER BY id"

        try:
            with self._connect() as connection:
                rows = connection.execute(
                    query,
                    parameters,
                ).fetchall()

            return pd.DataFrame([
                dict(row) for row in rows
            ])

        except sqlite3.Error as exc:
            raise DataStorageError(
                f"Could not retrieve {table}: {exc}"
            ) from exc

    
    def get_historical_matches(
        self,
        team: str | None = None,
        league: str | None = None,
    ) -> pd.DataFrame:
        """
        Retrieve historical matches with optional team and league filters.

        When a team is supplied, matches are returned whether the team
        played at home or away.
        """

        if team is None:
            conditions = []

            if league is not None:
                conditions.append(("league", league))

            return self._retrieve(
                "historical_matches",
                conditions,
            )

        query = """
            SELECT *
            FROM historical_matches
            WHERE (home_team = ? OR away_team = ?)
        """

        parameters = [team, team]

        if league is not None:
            query += " AND league = ?"
            parameters.append(league)

        query += " ORDER BY id"

        try:
            with self._connect() as connection:
                rows = connection.execute(
                    query,
                    parameters,
                ).fetchall()

            return pd.DataFrame([
                dict(row) for row in rows
            ])

        except sqlite3.Error as exc:
            raise DataStorageError(
                f"Could not retrieve historical matches: {exc}"
            ) from exc


    def get_fixtures(
        self,
        date: str | None = None,
    ) -> pd.DataFrame:
        conditions = []

        if date is not None:
            conditions.append(("date", date))

        return self._retrieve("fixtures", conditions)

    def get_odds(
        self,
        market: str | None = None,
    ) -> pd.DataFrame:
        conditions = []

        if market is not None:
            conditions.append(("market", market))

        return self._retrieve("odds", conditions)

    def clear_historical_matches(self) -> int:
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "DELETE FROM historical_matches"
                )
                return cursor.rowcount

        except sqlite3.Error as exc:
            raise DataStorageError(
                f"Could not clear historical matches: {exc}"
            ) from exc

    def get_record_counts(self) -> dict[str, int]:
        tables = [
            "historical_matches",
            "fixtures",
            "odds",
        ]

        counts = {}

        try:
            with self._connect() as connection:
                for table in tables:
                    row = connection.execute(
                        f"SELECT COUNT(*) FROM {table}"
                    ).fetchone()

                    counts[table] = int(row[0])

            return counts

        except sqlite3.Error as exc:
            raise DataStorageError(
                f"Could not retrieve record counts: {exc}"
            ) from exc

    def close(self) -> None:
        """Connections are opened per operation; nothing remains open."""
        return None
