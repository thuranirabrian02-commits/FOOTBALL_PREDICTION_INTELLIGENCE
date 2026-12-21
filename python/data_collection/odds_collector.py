
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd


class OddsCollectionError(Exception):
    """Raised when odds data cannot be collected or processed."""


@dataclass
class OddsCollectionResult:
    """Contains accepted odds, rejected records, and collection metadata."""

    odds: pd.DataFrame
    rejected: pd.DataFrame
    source_file: str
    total_rows: int
    accepted_rows: int
    rejected_rows: int
    duplicate_rows: int

    @property
    def success(self) -> bool:
        return self.accepted_rows > 0

    def summary(self) -> dict:
        return {
            "source_file": self.source_file,
            "total_rows": self.total_rows,
            "accepted_rows": self.accepted_rows,
            "rejected_rows": self.rejected_rows,
            "duplicate_rows": self.duplicate_rows,
            "success": self.success,
        }

    def save_processed(self, output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.odds.to_csv(path, index=False)

    def save_rejected(self, output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.rejected.to_csv(path, index=False)


class OddsCollector:
    """
    Collect and validate bookmaker odds from local CSV files.

    Imported prices are not assumed to be live. The collector preserves
    the source and collection timestamp supplied or present in the CSV.
    """

    REQUIRED_COLUMNS = {
        "fixture_date",
        "home_team",
        "away_team",
        "market",
        "selection",
        "odds",
    }

    COLUMN_ALIASES = {
        "fixture_date": [
            "date",
            "match_date",
            "fixture_date",
            "datetime",
            "event_date",
        ],
        "home_team": [
            "home_team",
            "hometeam",
            "home",
            "team_home",
        ],
        "away_team": [
            "away_team",
            "awayteam",
            "away",
            "team_away",
        ],
        "league": [
            "league",
            "div",
            "division",
            "competition",
        ],
        "market": [
            "market",
            "bet_type",
            "market_type",
        ],
        "selection": [
            "selection",
            "outcome",
            "pick",
        ],
        "odds": [
            "odds",
            "decimal_odds",
            "price",
            "bookmaker_odds",
        ],
        "bookmaker": [
            "bookmaker",
            "provider",
            "operator",
        ],
        "collected_at": [
            "collected_at",
            "collection_time",
            "timestamp",
            "odds_timestamp",
        ],
    }

    MARKET_ALIASES = {
        "1x2": "1x2",
        "match odds": "1x2",
        "full time result": "1x2",
        "match result": "1x2",
        "btts": "btts",
        "both teams to score": "btts",
        "over/under": "over_under",
        "over under": "over_under",
        "totals": "over_under",
        "goal totals": "over_under",
        "double chance": "double_chance",
        "draw no bet": "draw_no_bet",
        "asian handicap": "asian_handicap",
        "european handicap": "european_handicap",
        "first half 1x2": "first_half_1x2",
        "1st half 1x2": "first_half_1x2",
        "correct score": "correct_score",
    }

    SUPPORTED_MARKETS = set(MARKET_ALIASES.values())

    OUTPUT_COLUMNS = [
        "fixture_date",
        "home_team",
        "away_team",
        "league",
        "market",
        "selection",
        "odds",
        "bookmaker",
        "source",
        "collected_at",
    ]

    def collect(
        self,
        file_path: str | Path,
        source_name: Optional[str] = None,
        collected_at: Optional[datetime] = None,
    ) -> OddsCollectionResult:
        """
        Load and validate odds from a CSV file.

        If source_name is omitted, the CSV filename (without extension)
        becomes the source. A collection timestamp must be explicitly
        supplied or present in each input row.
        """
        path = Path(file_path)

        if not path.exists() or not path.is_file():
            raise OddsCollectionError(
                f"Odds file does not exist: {path}"
            )

        if path.suffix.lower() != ".csv":
            raise OddsCollectionError(
                "Only CSV files are supported."
            )

        try:
            raw = pd.read_csv(path)
        except Exception as exc:
            raise OddsCollectionError(
                f"Could not read odds CSV: {exc}"
            ) from exc

        if raw.empty:
            raise OddsCollectionError(
                "Odds CSV contains no records."
            )

        normalized = self._normalize_columns(raw)

        missing = self.REQUIRED_COLUMNS - set(normalized.columns)

        if missing:
            raise OddsCollectionError(
                f"Odds CSV is missing required columns: {sorted(missing)}"
            )

        timestamp = self._validate_collection_timestamp(collected_at)

        default_source = (
            self._clean_text(source_name)
            if source_name is not None
            else path.stem
        )

        if not default_source:
            raise OddsCollectionError(
                "The odds source name cannot be empty."
            )

        accepted_records = []
        rejected_records = []
        seen = set()
        duplicate_rows = 0

        for index, row in normalized.iterrows():
            record = row.to_dict()
            record["_source_row"] = index + 2

            cleaned, reason = self._validate_record(
                record=record,
                default_source=default_source,
                default_timestamp=timestamp,
            )

            if reason is not None:
                record["rejection_reason"] = reason
                rejected_records.append(record)
                continue

            duplicate_key = self._duplicate_key(cleaned)

            if duplicate_key in seen:
                duplicate_rows += 1
                record["rejection_reason"] = (
                    "Duplicate odds record"
                )
                rejected_records.append(record)
                continue

            seen.add(duplicate_key)
            accepted_records.append(cleaned)

        odds = pd.DataFrame(
            accepted_records,
            columns=self.OUTPUT_COLUMNS,
        )

        rejected = pd.DataFrame(rejected_records)

        return OddsCollectionResult(
            odds=odds,
            rejected=rejected,
            source_file=path.name,
            total_rows=len(normalized),
            accepted_rows=len(odds),
            rejected_rows=len(rejected),
            duplicate_rows=duplicate_rows,
        )

    def _normalize_columns(
        self,
        frame: pd.DataFrame,
    ) -> pd.DataFrame:
        """Normalize input column names and supported aliases."""
        normalized = frame.copy()

        normalized.columns = [
            str(column).strip().lower().replace(" ", "_")
            for column in normalized.columns
        ]

        rename_map = {}

        for standard_name, aliases in self.COLUMN_ALIASES.items():
            if standard_name in normalized.columns:
                continue

            for alias in aliases:
                alias_normalized = (
                    alias.strip().lower().replace(" ", "_")
                )

                if alias_normalized in normalized.columns:
                    rename_map[alias_normalized] = standard_name
                    break

        normalized = normalized.rename(columns=rename_map)

        for optional_column in (
            "league",
            "bookmaker",
            "collected_at",
        ):
            if optional_column not in normalized.columns:
                normalized[optional_column] = None

        return normalized

    @staticmethod
    def _clean_text(value) -> str:
        """Convert a value into clean text."""
        if value is None or pd.isna(value):
            return ""

        return str(value).strip()

    @staticmethod
    def _validate_collection_timestamp(
        value: Optional[datetime],
    ) -> Optional[pd.Timestamp]:
        """Validate an explicitly supplied collection timestamp."""
        if value is None:
            return None

        try:
            timestamp = pd.Timestamp(value)
        except Exception as exc:
            raise OddsCollectionError(
                "Invalid collection timestamp."
            ) from exc

        if timestamp.tzinfo is None:
            raise OddsCollectionError(
                "Collection timestamp must include a timezone."
            )

        return timestamp.tz_convert("UTC")

    @staticmethod
    def _parse_fixture_date(value) -> Optional[pd.Timestamp]:
        """Parse a fixture date."""
        if value is None or pd.isna(value):
            return None

        try:
            parsed = pd.to_datetime(value, errors="coerce")
        except Exception:
            return None

        if pd.isna(parsed):
            return None

        return pd.Timestamp(parsed)

    @staticmethod
    def _parse_row_timestamp(value) -> Optional[pd.Timestamp]:
        """Parse a row-level collection timestamp as UTC."""
        if value is None or pd.isna(value):
            return None

        try:
            parsed = pd.to_datetime(
                value,
                errors="coerce",
                utc=True,
            )
        except Exception:
            return None

        if pd.isna(parsed):
            return None

        return pd.Timestamp(parsed)

    @staticmethod
    def _normalize_market(value: str) -> Optional[str]:
        """Convert supported market labels into canonical names."""
        cleaned = " ".join(
            value.strip().lower().replace("_", " ").split()
        )

        return OddsCollector.MARKET_ALIASES.get(cleaned)

    def _validate_record(
        self,
        record: dict,
        default_source: str,
        default_timestamp: Optional[pd.Timestamp],
    ) -> tuple[Optional[dict], Optional[str]]:
        """Validate and normalize one odds record."""
        fixture_date = self._parse_fixture_date(
            record.get("fixture_date")
        )

        if fixture_date is None:
            return None, "Missing or invalid fixture date"

        home_team = self._clean_text(record.get("home_team"))
        away_team = self._clean_text(record.get("away_team"))

        if not home_team or not away_team:
            return None, "Missing home or away team"

        if home_team.casefold() == away_team.casefold():
            return None, "Home and away teams cannot be identical"

        market_text = self._clean_text(record.get("market"))

        if not market_text:
            return None, "Missing market"

        market = self._normalize_market(market_text)

        if market is None or market not in self.SUPPORTED_MARKETS:
            return None, f"Unsupported market: {market_text}"

        selection = self._clean_text(record.get("selection"))

        if not selection:
            return None, "Missing selection"

        try:
            odds = float(record.get("odds"))
        except (TypeError, ValueError):
            return None, "Invalid decimal odds"

        if pd.isna(odds) or odds <= 1.0:
            return None, "Decimal odds must be greater than 1.0"

        bookmaker = self._clean_text(record.get("bookmaker"))

        # Source and bookmaker are deliberately separate:
        # source_name or CSV filename identifies the data source.
        # bookmaker identifies the bookmaker in the input record.
        source = default_source

        row_timestamp = self._parse_row_timestamp(
            record.get("collected_at")
        )

        timestamp = row_timestamp or default_timestamp

        if timestamp is None:
            return None, "Missing or invalid collection timestamp"

        league = self._clean_text(record.get("league"))

        cleaned = {
            "fixture_date": fixture_date,
            "home_team": home_team,
            "away_team": away_team,
            "league": league,
            "market": market,
            "selection": selection,
            "odds": odds,
            "bookmaker": bookmaker or source,
            "source": source,
            "collected_at": timestamp,
        }

        return cleaned, None

    @staticmethod
    def _duplicate_key(record: dict) -> tuple:
        """Build a duplicate key preserving bookmaker distinctions."""
        fixture_date = pd.Timestamp(
            record["fixture_date"]
        ).isoformat()

        collected_at = pd.Timestamp(
            record["collected_at"]
        ).isoformat()

        return (
            fixture_date,
            record["home_team"].casefold(),
            record["away_team"].casefold(),
            record["league"].casefold(),
            record["market"].casefold(),
            record["selection"].casefold(),
            record["bookmaker"].casefold(),
            collected_at,
        )
