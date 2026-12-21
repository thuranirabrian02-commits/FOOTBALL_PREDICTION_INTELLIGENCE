
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


class FixtureCollectionError(Exception):
    """Raised when fixture data cannot be imported or processed."""


@dataclass
class FixtureCollectionResult:
    """Contains accepted fixtures, rejected fixtures, and import statistics."""

    fixtures: pd.DataFrame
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
        }


class FixtureCollector:
    """
    Imports and validates upcoming football fixtures from CSV files.

    This engine does not download fixtures from the internet.
    It creates a consistent fixture dataset for downstream analysis.
    """

    REQUIRED_COLUMNS = (
        "date",
        "home_team",
        "away_team",
    )

    OPTIONAL_COLUMNS = (
        "fixture_id",
        "league",
        "season",
        "kickoff_time",
        "timezone",
        "venue",
        "status",
        "source",
    )

    COLUMN_ALIASES = {
        "fixtureid": "fixture_id",
        "fixture_id": "fixture_id",
        "id": "fixture_id",
        "date": "date",
        "match_date": "date",
        "fixture_date": "date",
        "datetime": "date",
        "hometeam": "home_team",
        "home_team": "home_team",
        "home": "home_team",
        "awayteam": "away_team",
        "away_team": "away_team",
        "away": "away_team",
        "div": "league",
        "division": "league",
        "league": "league",
        "competition": "league",
        "season": "season",
        "time": "kickoff_time",
        "kickoff": "kickoff_time",
        "kickoff_time": "kickoff_time",
        "timezone": "timezone",
        "venue": "venue",
        "status": "status",
        "source": "source",
    }

    OUTPUT_COLUMNS = [
        "fixture_id",
        "date",
        "kickoff_time",
        "timezone",
        "league",
        "season",
        "home_team",
        "away_team",
        "venue",
        "status",
        "source",
        "source_file",
    ]

    def __init__(self, dayfirst: bool = True):
        """
        Args:
            dayfirst: True for dates such as 21/12/2026.
        """
        self.dayfirst = dayfirst

    @staticmethod
    def _normalize_header(header: str) -> str:
        """Normalize headers for reliable column matching."""
        return (
            str(header)
            .strip()
            .lower()
            .replace(" ", "")
            .replace("-", "_")
        )

    def _read_csv(self, file_path: Path) -> pd.DataFrame:
        """Read CSV with common encoding fallbacks."""
        errors = []

        for encoding in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                return pd.read_csv(file_path, encoding=encoding)

            except UnicodeDecodeError as exc:
                errors.append(str(exc))

            except pd.errors.EmptyDataError as exc:
                raise FixtureCollectionError(
                    f"The CSV file is empty: {file_path}"
                ) from exc

            except pd.errors.ParserError as exc:
                raise FixtureCollectionError(
                    f"Could not parse CSV file: {exc}"
                ) from exc

        raise FixtureCollectionError(
            "Could not decode CSV file. "
            f"Details: {'; '.join(errors)}"
        )

    def _standardize_columns(
        self,
        frame: pd.DataFrame,
    ) -> pd.DataFrame:
        """Rename recognized source columns to canonical names."""
        rename_map = {}

        for column in frame.columns:
            normalized = self._normalize_header(column)
            canonical = self.COLUMN_ALIASES.get(normalized)

            if canonical:
                rename_map[column] = canonical

        standardized = frame.rename(columns=rename_map).copy()

        standardized = standardized.loc[
            :,
            ~standardized.columns.duplicated(keep="first"),
        ]

        return standardized

    @staticmethod
    def _clean_text(value) -> Optional[str]:
        """Return clean text or None for missing values."""
        if pd.isna(value):
            return None

        cleaned = str(value).strip()

        if not cleaned or cleaned.casefold() in {
            "nan",
            "none",
            "null",
            "nat",
        }:
            return None

        return cleaned

    def load_csv(
        self,
        file_path: str | Path,
        league: Optional[str] = None,
        season: Optional[str] = None,
    ) -> FixtureCollectionResult:
        """
        Load and validate fixtures from one CSV file.

        Args:
            file_path: CSV file path.
            league: Optional league metadata applied to every row.
            season: Optional season metadata applied to every row.

        Returns:
            FixtureCollectionResult.
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Fixture CSV file not found: {path}"
            )

        if not path.is_file():
            raise FixtureCollectionError(
                f"Path is not a file: {path}"
            )

        if path.suffix.lower() != ".csv":
            raise FixtureCollectionError(
                "Only CSV files are supported."
            )

        raw = self._read_csv(path)

        if raw.empty:
            raise FixtureCollectionError(
                "CSV file contains no fixture records."
            )

        frame = self._standardize_columns(raw)

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in frame.columns
        ]

        if missing_columns:
            raise FixtureCollectionError(
                "CSV is missing required columns: "
                + ", ".join(missing_columns)
            )

        total_rows = len(frame)

        # Create optional columns.
        for column in self.OPTIONAL_COLUMNS:
            if column not in frame.columns:
                frame[column] = None

        # Explicit metadata takes priority over source values.
        if league is not None:
            frame["league"] = league

        if season is not None:
            frame["season"] = season

        # Clean team names and optional text fields.
        text_columns = (
            "fixture_id",
            "home_team",
            "away_team",
            "league",
            "season",
            "kickoff_time",
            "timezone",
            "venue",
            "status",
            "source",
        )

        for column in text_columns:
            frame[column] = frame[column].apply(
                self._clean_text
            )

        # Parse fixture dates.
        frame["date"] = pd.to_datetime(
            frame["date"],
            dayfirst=self.dayfirst,
            errors="coerce",
            format="mixed",
        ).dt.normalize()

        # Validate records.
        reasons = []

        for _, row in frame.iterrows():
            row_reasons = []

            if pd.isna(row["date"]):
                row_reasons.append(
                    "invalid_or_missing_date"
                )

            if row["home_team"] is None:
                row_reasons.append("missing_home_team")

            if row["away_team"] is None:
                row_reasons.append("missing_away_team")

            if (
                row["home_team"] is not None
                and row["away_team"] is not None
                and row["home_team"].casefold()
                == row["away_team"].casefold()
            ):
                row_reasons.append(
                    "home_and_away_team_are_identical"
                )

            reasons.append(";".join(row_reasons))

        frame["rejection_reason"] = reasons

        valid_mask = frame["rejection_reason"].eq("")

        valid = frame.loc[valid_mask].copy()
        rejected = frame.loc[~valid_mask].copy()

        # Identify duplicate fixtures.
        # Kickoff time is included so separate scheduled matches
        # between the same teams on the same date are not merged.
        valid["league"] = (
            valid["league"]
            .astype("string")
            .fillna("")
            .str.strip()
        )

        valid["kickoff_time"] = (
            valid["kickoff_time"]
            .astype("string")
            .fillna("")
            .str.strip()
        )

        duplicate_mask = valid.duplicated(
            subset=[
                "date",
                "league",
                "home_team",
                "away_team",
                "kickoff_time",
            ],
            keep="first",
        )

        duplicate_rows = int(duplicate_mask.sum())

        if duplicate_rows:
            duplicates = valid.loc[duplicate_mask].copy()

            duplicates["rejection_reason"] = (
                "duplicate_fixture"
            )

            rejected = pd.concat(
                [rejected, duplicates],
                ignore_index=True,
            )

            valid = valid.loc[~duplicate_mask].copy()

        # Preserve the source filename.
        valid["source_file"] = path.name

        rejected["source_file"] = path.name

        # Stable output schema.
        for column in self.OUTPUT_COLUMNS:
            if column not in valid.columns:
                valid[column] = pd.NA

            if column not in rejected.columns:
                rejected[column] = pd.NA

        fixtures = valid[self.OUTPUT_COLUMNS].reset_index(
            drop=True
        )

        rejected_rows = len(rejected)

        return FixtureCollectionResult(
            fixtures=fixtures,
            rejected=rejected.reset_index(drop=True),
            source_file=str(path),
            total_rows=total_rows,
            accepted_rows=len(fixtures),
            rejected_rows=rejected_rows,
            duplicate_rows=duplicate_rows,
        )

    @staticmethod
    def save_processed(
        result: FixtureCollectionResult,
        output_path: str | Path,
    ) -> Path:
        """Save accepted fixtures to a processed CSV file."""
        path = Path(output_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        result.fixtures.to_csv(
            path,
            index=False,
            encoding="utf-8-sig",
        )

        return path

    @staticmethod
    def save_rejected(
        result: FixtureCollectionResult,
        output_path: str | Path,
    ) -> Path:
        """Save rejected fixtures and their rejection reasons."""
        path = Path(output_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        result.rejected.to_csv(
            path,
            index=False,
            encoding="utf-8-sig",
        )

        return path
