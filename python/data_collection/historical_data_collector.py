from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

class HistoricalDataError(Exception):
    """Raised when historical football data cannot be processed."""

@dataclass
class HistoricalDataResult:
    """Contains accepted records, rejected records, and import statistics."""

    matches: pd.DataFrame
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

class HistoricalDataCollector:
    """
    Imports and validates historical football match CSV files.

    Supports common Football-Data.co.uk column names and produces
    a consistent dataset suitable for later analysis and backtesting.

    This engine does not download data from the internet.
    """

    REQUIRED_COLUMNS = (
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    )

    OPTIONAL_COLUMNS = (
        "half_time_home_goals",
        "half_time_away_goals",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target",
        "home_corners",
        "away_corners",
        "home_fouls",
        "away_fouls",
        "home_yellow_cards",
        "away_yellow_cards",
        "home_red_cards",
        "away_red_cards",
        "odds_home",
        "odds_draw",
        "odds_away",
        "odds_over_25",
        "odds_under_25",
    )

    COLUMN_ALIASES = {
        "div": "league",
        "division": "league",
        "league": "league",
        "date": "date",
        "time": "kickoff_time",
        "hometeam": "home_team",
        "home_team": "home_team",
        "awayteam": "away_team",
        "away_team": "away_team",
        "fthg": "home_goals",
        "ftag": "away_goals",
        "ftr": "full_time_result",
        "hthg": "half_time_home_goals",
        "htag": "half_time_away_goals",
        "htr": "half_time_result",
        "hs": "home_shots",
        "as": "away_shots",
        "hst": "home_shots_on_target",
        "ast": "away_shots_on_target",
        "hc": "home_corners",
        "ac": "away_corners",
        "hf": "home_fouls",
        "af": "away_fouls",
        "hy": "home_yellow_cards",
        "ay": "away_yellow_cards",
        "hr": "home_red_cards",
        "ar": "away_red_cards",
        "b365h": "odds_home",
        "b365d": "odds_draw",
        "b365a": "odds_away",
        "b365>2.5": "odds_over_25",
        "b365<2.5": "odds_under_25",
        "season": "season",
    }

    OUTPUT_COLUMNS = [
        "date",
        "league",
        "season",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "full_time_result",
        "half_time_home_goals",
        "half_time_away_goals",
        "half_time_result",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target",
        "home_corners",
        "away_corners",
        "home_fouls",
        "away_fouls",
        "home_yellow_cards",
        "away_yellow_cards",
        "home_red_cards",
        "away_red_cards",   
        "odds_home",
        "odds_draw",
        "odds_away",
        "odds_over_25",
        "odds_under_25",
        "source_file",
    ]

    def __init__(self, dayfirst: bool = True):
        """
        Args:
            dayfirst: True for dates such as 19/12/2026.
        """
        self.dayfirst = dayfirst

    @staticmethod
    def _normalize_header(header: str) -> str:
        """Normalize CSV column names for reliable matching."""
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
                raise HistoricalDataError(
                    f"The CSV file is empty: {file_path}"
                ) from exc
            except pd.errors.ParserError as exc:
                raise HistoricalDataError(
                    f"Could not parse CSV file: {exc}"
                ) from exc

        raise HistoricalDataError(
            f"Could not decode CSV file. Tried UTF-8, CP1252 and Latin-1. "
            f"Details: {'; '.join(errors)}"
        )

    def _standardize_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Rename known source columns to standard internal names."""
        rename_map = {}

        for column in frame.columns:
            normalized = self._normalize_header(column)
            canonical = self.COLUMN_ALIASES.get(normalized)

            if canonical:
                rename_map[column] = canonical

        standardized = frame.rename(columns=rename_map).copy()

        # If aliases create duplicate canonical names, retain the first.
        standardized = standardized.loc[
            :, ~standardized.columns.duplicated(keep="first")
        ]

        return standardized

    @staticmethod
    def _clean_team_name(value) -> Optional[str]:
        if pd.isna(value):
            return None

        cleaned = str(value).strip()

        if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
            return None

        return cleaned

    @staticmethod
    def _valid_score(value) -> bool:
        if pd.isna(value):
            return False

        try:
            number = float(value)
        except (TypeError, ValueError):
            return False

        return number >= 0 and number.is_integer()

    def load_csv(
        self,
        file_path: str | Path,
        league: Optional[str] = None,
        season: Optional[str] = None,
    ) -> HistoricalDataResult:
        """
        Load and validate one historical football CSV file.

        Args:
            file_path: Path to the CSV file.
            league: Optional league name to apply to all imported rows.
            season: Optional season label to apply to all imported rows.

        Returns:
            HistoricalDataResult with accepted and rejected rows.
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        if not path.is_file():
            raise HistoricalDataError(f"Path is not a file: {path}")

        if path.suffix.lower() != ".csv":
            raise HistoricalDataError("Only CSV files are supported.")

        raw = self._read_csv(path)

        if raw.empty:
            raise HistoricalDataError("CSV file contains no match records.")

        frame = self._standardize_columns(raw)

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in frame.columns
        ]

        if missing_columns:
            raise HistoricalDataError(
                "CSV is missing required columns: "
                + ", ".join(missing_columns)
            )

        total_rows = len(frame)

        # Apply optional metadata. Explicit arguments take priority.
        if "league" not in frame.columns:
            frame["league"] = None

        if "season" not in frame.columns:
            frame["season"] = None

        if league is not None:
            frame["league"] = league

        if season is not None:
            frame["season"] = season

        # Clean team names.
        frame["home_team"] = frame["home_team"].apply(
            self._clean_team_name
        )
        frame["away_team"] = frame["away_team"].apply(
            self._clean_team_name
        )

        # Parse match dates.
        frame["date"] = pd.to_datetime(
            frame["date"],
            dayfirst=self.dayfirst,
            errors="coerce",
            format="mixed",
        ).dt.normalize()

        # Convert score fields.
        for column in ("home_goals", "away_goals"):
            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

        # Create missing optional columns.
        for column in self.OPTIONAL_COLUMNS:
            if column not in frame.columns:
                frame[column] = pd.NA

        numeric_columns = [
            column
            for column in self.OPTIONAL_COLUMNS
            if column not in {
                "half_time_result",
            }
        ]

        for column in numeric_columns:
            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

        # Determine validity and explain rejected records.
        reasons = []

        for _, row in frame.iterrows():
            row_reasons = []

            if pd.isna(row["date"]):
                row_reasons.append("invalid_or_missing_date")

            home_team = row["home_team"]
            away_team = row["away_team"]

            home_team_missing = (
                pd.isna(home_team) or not str(home_team).strip()
            )
            away_team_missing = (
                pd.isna(away_team) or not str(away_team).strip()
            )

            if home_team_missing:
                row_reasons.append("missing_home_team")

            if away_team_missing:
                row_reasons.append("missing_away_team")

            if not home_team_missing and not away_team_missing:
                if (
                    str(home_team).strip().casefold()
                    == str(away_team).strip().casefold()
                ):
                    row_reasons.append(
                        "home_and_away_team_are_identical"
                    )

            if not self._valid_score(row["home_goals"]):
                row_reasons.append("invalid_home_goals")

            if not self._valid_score(row["away_goals"]):
                row_reasons.append("invalid_away_goals")

            reasons.append(";".join(row_reasons))

        frame["rejection_reason"] = reasons

        valid_mask = frame["rejection_reason"].eq("")
        valid = frame.loc[valid_mask].copy()
        rejected = frame.loc[~valid_mask].copy()

        # Derive the full-time result from the actual score.
        calculated_results = []

        for _, row in valid.iterrows():
            if row["home_goals"] > row["away_goals"]:
                calculated_results.append("H")
            elif row["home_goals"] < row["away_goals"]:
                calculated_results.append("A")
            else:
                calculated_results.append("D")

        calculated = pd.Series(
            calculated_results,
            index=valid.index,
            dtype="object",
        )

        # Source result is retained only if it agrees with the score.
        if "full_time_result" in valid.columns:
            source_result = (
                valid["full_time_result"]
                .astype("string")
                .str.strip()
                .str.upper()
            )

            mismatch = (
                source_result.notna()
                & source_result.ne("")
                & source_result.ne(calculated)
            )

            if mismatch.any():
                mismatched = valid.loc[mismatch].copy()
                mismatched["rejection_reason"] = (
                    "full_time_result_does_not_match_score"
                )

                rejected = pd.concat(
                    [rejected, mismatched],
                    ignore_index=True,
                )

                valid = valid.loc[~mismatch].copy()
                calculated = calculated.loc[valid.index]

        valid["full_time_result"] = calculated

        # Calculate half-time result when half-time scores are available.
        half_time_results = []

        for _, row in valid.iterrows():
            home_ht = row["half_time_home_goals"]
            away_ht = row["half_time_away_goals"]

            if pd.isna(home_ht) or pd.isna(away_ht):
                half_time_results.append(pd.NA)
            elif home_ht > away_ht:
                half_time_results.append("H")
            elif home_ht < away_ht:
                half_time_results.append("A")
            else:
                half_time_results.append("D")

        valid["half_time_result"] = half_time_results

        # Identify duplicate fixtures using league, date and teams.
        valid["league"] = valid["league"].astype("string").fillna("").str.strip()
        valid["season"] = valid["season"].astype("string").fillna("").str.strip()

        duplicate_mask = valid.duplicated(
            subset=[
                "date",
                "league",
                "home_team",
                "away_team",
            ],
            keep="first",
        )

        duplicate_rows = int(duplicate_mask.sum())

        if duplicate_rows:
            duplicates = valid.loc[duplicate_mask].copy()
            duplicates["rejection_reason"] = "duplicate_fixture"

            rejected = pd.concat(
                [rejected, duplicates],
                ignore_index=True,
            )

            valid = valid.loc[~duplicate_mask].copy()

        # Record the origin of every accepted match.
        valid["source_file"] = path.name

        # Ensure a stable output schema.
        for column in self.OUTPUT_COLUMNS:
            if column not in valid.columns:
                valid[column] = pd.NA

        matches = valid[self.OUTPUT_COLUMNS].reset_index(drop=True)

        rejected_rows = len(rejected)

        if "source_file" not in rejected.columns:
            rejected["source_file"] = path.name

        return HistoricalDataResult(
            matches=matches,
            rejected=rejected.reset_index(drop=True),
            source_file=str(path),
            total_rows=total_rows,
            accepted_rows=len(matches),
            rejected_rows=rejected_rows,
            duplicate_rows=duplicate_rows,
        )

    @staticmethod
    def save_processed(
        result: HistoricalDataResult,
        output_path: str | Path,
    ) -> Path:
        """Save accepted match records to a processed CSV file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        result.matches.to_csv(path, index=False, encoding="utf-8-sig")

        return path

    @staticmethod
    def save_rejected(
        result: HistoricalDataResult,
        output_path: str | Path,
    ) -> Path:
        """Save rejected records and their reasons for inspection."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        result.rejected.to_csv(path, index=False, encoding="utf-8-sig")

        return path