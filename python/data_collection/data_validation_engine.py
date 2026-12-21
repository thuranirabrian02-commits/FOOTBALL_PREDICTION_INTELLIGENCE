
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


class DataValidationError(Exception):
    """Raised when a dataset cannot be validated."""


@dataclass
class DataValidationResult:
    """Stores validated records, rejected records and statistics."""

    validated: pd.DataFrame
    rejected: pd.DataFrame
    dataset_type: str
    total_rows: int
    valid_rows: int
    rejected_rows: int
    duplicate_rows: int

    @property
    def success(self) -> bool:
        return self.valid_rows > 0

    def summary(self) -> dict[str, Any]:
        return {
            "dataset_type": self.dataset_type,
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "rejected_rows": self.rejected_rows,
            "duplicate_rows": self.duplicate_rows,
        }


class DataValidationEngine:
    """Validates historical matches, fixtures and bookmaker odds."""

    DATASET_REQUIREMENTS = {
        "historical": (
            "date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
        ),
        "fixtures": (
            "date",
            "home_team",
            "away_team",
        ),
        "odds": (
            "fixture_date",
            "home_team",
            "away_team",
            "market",
            "selection",
            "odds",
            "collected_at",
        ),
    }

    DUPLICATE_COLUMNS = {
        "historical": (
            "date",
            "league",
            "home_team",
            "away_team",
        ),
        "fixtures": (
            "date",
            "league",
            "home_team",
            "away_team",
            "kickoff_time",
        ),
        "odds": (
            "fixture_date",
            "league",
            "home_team",
            "away_team",
            "market",
            "selection",
            "bookmaker",
            "collected_at",
        ),
    }

    def validate(
        self,
        data: pd.DataFrame,
        dataset_type: str,
    ) -> DataValidationResult:

        if not isinstance(data, pd.DataFrame):
            raise DataValidationError(
                "Input data must be a pandas DataFrame."
            )

        if not isinstance(dataset_type, str):
            raise DataValidationError(
                "Dataset type must be a string."
            )

        dataset_type = dataset_type.strip().lower()

        if dataset_type not in self.DATASET_REQUIREMENTS:
            raise DataValidationError(
                f"Unsupported dataset type: {dataset_type}"
            )

        required = self.DATASET_REQUIREMENTS[dataset_type]

        missing = [
            column for column in required
            if column not in data.columns
        ]

        if missing:
            raise DataValidationError(
                f"Missing required columns: {', '.join(missing)}"
            )

        working = data.copy().reset_index(drop=True)
        total_rows = len(working)

        if total_rows == 0:
            rejected = working.copy()
            rejected["rejection_reason"] = pd.Series(dtype="object")

            return DataValidationResult(
                validated=working,
                rejected=rejected,
                dataset_type=dataset_type,
                total_rows=0,
                valid_rows=0,
                rejected_rows=0,
                duplicate_rows=0,
            )

        reasons: list[list[str]] = [
            [] for _ in range(total_rows)
        ]

        self._validate_teams(working, reasons)
        self._validate_dates(working, dataset_type, reasons)

        if dataset_type == "historical":
            self._validate_scores(working, reasons)

        elif dataset_type == "odds":
            self._validate_odds(working, reasons)

        invalid_mask = pd.Series(
            [bool(reason) for reason in reasons],
            index=working.index,
        )

        duplicate_mask = pd.Series(
            False,
            index=working.index,
        )

        eligible = working.loc[~invalid_mask]

        duplicate_columns = [
            column
            for column in self.DUPLICATE_COLUMNS[dataset_type]
            if column in working.columns
        ]

        if duplicate_columns and not eligible.empty:
            duplicate_mask.loc[eligible.index] = (
                eligible.duplicated(
                    subset=duplicate_columns,
                    keep="first",
                )
            )

        for index in working.index[duplicate_mask]:
            reasons[index].append("Duplicate record")

        rejected_mask = invalid_mask | duplicate_mask
        valid_mask = ~rejected_mask

        rejected = working.loc[rejected_mask].copy()

        rejected["rejection_reason"] = [
            "; ".join(reasons[index])
            for index in rejected.index
        ]

        validated = working.loc[valid_mask].copy()

        duplicate_rows = int(duplicate_mask.sum())
        valid_rows = int(valid_mask.sum())
        rejected_rows = int(rejected_mask.sum())

        return DataValidationResult(
            validated=validated.reset_index(drop=True),
            rejected=rejected.reset_index(drop=True),
            dataset_type=dataset_type,
            total_rows=total_rows,
            valid_rows=valid_rows,
            rejected_rows=rejected_rows,
            duplicate_rows=duplicate_rows,
        )

    @staticmethod
    def _is_missing(value: Any) -> bool:
        try:
            return bool(pd.isna(value))
        except (TypeError, ValueError):
            return False

    @classmethod
    def _clean_text(cls, value: Any) -> str:
        if cls._is_missing(value):
            return ""
        return str(value).strip()

    def _validate_teams(
        self,
        data: pd.DataFrame,
        reasons: list[list[str]],
    ) -> None:

        for index, row in data.iterrows():
            home = self._clean_text(row["home_team"])
            away = self._clean_text(row["away_team"])

            if not home:
                reasons[index].append("Missing home team")

            if not away:
                reasons[index].append("Missing away team")

            if (
                home
                and away
                and home.casefold() == away.casefold()
            ):
                reasons[index].append(
                    "Home team and away team cannot be identical"
                )

    def _validate_dates(
        self,
        data: pd.DataFrame,
        dataset_type: str,
        reasons: list[list[str]],
    ) -> None:

        date_column = (
            "fixture_date"
            if dataset_type == "odds"
            else "date"
        )

        for index, value in data[date_column].items():
            parsed = pd.to_datetime(
                value,
                errors="coerce",
            )

            if pd.isna(parsed):
                reasons[index].append(
                    f"Invalid or missing {date_column}"
                )

        if dataset_type == "odds":
            for index, value in data["collected_at"].items():
                parsed = pd.to_datetime(
                    value,
                    errors="coerce",
                    utc=True,
                )

                if pd.isna(parsed):
                    reasons[index].append(
                        "Invalid or missing collected_at timestamp"
                    )

    def _validate_scores(
        self,
        data: pd.DataFrame,
        reasons: list[list[str]],
    ) -> None:

        for index, row in data.iterrows():
            for column in ("home_goals", "away_goals"):
                value = row[column]

                if self._is_missing(value):
                    reasons[index].append(
                        f"Missing {column}"
                    )
                    continue

                try:
                    number = float(value)
                except (TypeError, ValueError, OverflowError):
                    reasons[index].append(
                        f"Invalid {column}: must be numeric"
                    )
                    continue

                if not pd.notna(number):
                    reasons[index].append(
                        f"Invalid {column}: must be numeric"
                    )
                elif number < 0:
                    reasons[index].append(
                        f"Invalid {column}: cannot be negative"
                    )
                elif not number.is_integer():
                    reasons[index].append(
                        f"Invalid {column}: must be a whole number"
                    )

    def _validate_odds(
        self,
        data: pd.DataFrame,
        reasons: list[list[str]],
    ) -> None:

        for index, row in data.iterrows():
            market = self._clean_text(row["market"])
            selection = self._clean_text(row["selection"])

            if not market:
                reasons[index].append("Missing market")

            if not selection:
                reasons[index].append("Missing selection")

            value = row["odds"]

            if self._is_missing(value):
                reasons[index].append("Missing odds")
                continue

            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                reasons[index].append(
                    "Invalid odds: must be numeric"
                )
                continue

            if not pd.notna(number):
                reasons[index].append(
                    "Invalid odds: must be numeric"
                )
            elif number <= 1.0:
                reasons[index].append(
                    "Invalid odds: decimal odds must be greater than 1.0"
                )
