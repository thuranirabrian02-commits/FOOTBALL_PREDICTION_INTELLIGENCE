
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from typing import Any


class FixturePrioritisationError(ValueError):
    """Raised when fixture prioritisation input is invalid."""


@dataclass(frozen=True)
class FixturePriorityCandidate:
    fixture_id: str
    competition: str
    home_team: str
    away_team: str
    kickoff: datetime | str
    data_quality_score: float
    prediction_confidence: float
    market_count: int
    uncertainty_score: float
    freshness_status: str = "READY"


@dataclass(frozen=True)
class FixturePriority:
    fixture_id: str
    competition: str
    home_team: str
    away_team: str
    kickoff: datetime
    data_quality_score: float
    prediction_confidence: float
    market_count: int
    uncertainty_score: float
    freshness_status: str
    priority_score: float
    rank: int
    status: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class FixturePrioritisationResult:
    candidates: tuple[FixturePriority, ...]
    candidate_count: int
    prioritised_count: int
    review_count: int
    excluded_count: int
    status: str
    warnings: tuple[str, ...]


class FixturePrioritisationEngine:
    """Rank fixtures for deeper analysis using explicit quality indicators.

    Scores are heuristic prioritisation scores, not probabilities of winning
    or betting-value estimates.

    Inputs are supplied by upstream engines. This engine does not fetch
    fixtures, create predictions, assess bookmaker odds, or place bets.
    """

    FRESHNESS_STATUSES = {
        "READY",
        "READY_WITH_WARNINGS",
        "BLOCKED",
        "NO_DATA",
    }

    DEFAULT_WEIGHTS = {
        "data_quality": 0.35,
        "prediction_confidence": 0.30,
        "market_availability": 0.20,
        "uncertainty": 0.15,
    }

    def __init__(
        self,
        *,
        minimum_data_quality: float = 0.50,
        minimum_prediction_confidence: float = 0.40,
        minimum_market_count: int = 1,
        minimum_priority_score: float = 0.55,
        maximum_market_count: int = 10,
    ) -> None:
        self.minimum_data_quality = self._validate_unit_interval(
            minimum_data_quality,
            "minimum_data_quality",
        )
        self.minimum_prediction_confidence = self._validate_unit_interval(
            minimum_prediction_confidence,
            "minimum_prediction_confidence",
        )
        self.minimum_priority_score = self._validate_unit_interval(
            minimum_priority_score,
            "minimum_priority_score",
        )

        if (
            isinstance(minimum_market_count, bool)
            or not isinstance(minimum_market_count, int)
            or minimum_market_count < 0
        ):
            raise FixturePrioritisationError(
                "minimum_market_count must be a non-negative integer."
            )

        if (
            isinstance(maximum_market_count, bool)
            or not isinstance(maximum_market_count, int)
            or maximum_market_count < 1
        ):
            raise FixturePrioritisationError(
                "maximum_market_count must be a positive integer."
            )

        if minimum_market_count > maximum_market_count:
            raise FixturePrioritisationError(
                "minimum_market_count cannot exceed maximum_market_count."
            )

        self.minimum_market_count = minimum_market_count
        self.maximum_market_count = maximum_market_count

    @staticmethod
    def _validate_unit_interval(value: Any, field_name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise FixturePrioritisationError(
                f"{field_name} must be a finite number between 0 and 1."
            )

        numeric_value = float(value)

        if not isfinite(numeric_value) or not 0 <= numeric_value <= 1:
            raise FixturePrioritisationError(
                f"{field_name} must be a finite number between 0 and 1."
            )

        return numeric_value

    @staticmethod
    def _get_field(record: Any, field_name: str) -> Any:
        if isinstance(record, dict):
            return record.get(field_name)
        return getattr(record, field_name, None)

    @staticmethod
    def _parse_kickoff(value: Any) -> datetime:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, str):
            normalized = value.strip()

            if not normalized:
                raise FixturePrioritisationError(
                    "kickoff cannot be an empty string."
                )

            if normalized.endswith("Z"):
                normalized = normalized[:-1] + "+00:00"

            try:
                parsed = datetime.fromisoformat(normalized)
            except ValueError as exc:
                raise FixturePrioritisationError(
                    f"Invalid kickoff datetime: {value!r}."
                ) from exc
        else:
            raise FixturePrioritisationError(
                "kickoff must be a datetime or ISO datetime string."
            )

        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    @classmethod
    def _normalize_candidate(cls, record: Any) -> FixturePriorityCandidate:
        if not isinstance(record, dict) and not hasattr(record, "__dict__"):
            raise FixturePrioritisationError(
                "Each candidate must be a dictionary or an object."
            )

        fixture_id = cls._get_field(record, "fixture_id")
        if isinstance(fixture_id, bool) or not isinstance(
            fixture_id, (str, int)
        ):
            raise FixturePrioritisationError(
                "fixture_id must be a non-empty string or integer."
            )

        fixture_id = str(fixture_id).strip()
        if not fixture_id:
            raise FixturePrioritisationError(
                "fixture_id cannot be empty."
            )

        text_values: dict[str, str] = {}

        for field in ("competition", "home_team", "away_team"):
            value = cls._get_field(record, field)

            if not isinstance(value, str) or not value.strip():
                raise FixturePrioritisationError(
                    f"{field} must be a non-empty string."
                )

            text_values[field] = value.strip()

        if text_values["home_team"].casefold() == text_values["away_team"].casefold():
            raise FixturePrioritisationError(
                "home_team and away_team must be different."
            )

        data_quality = cls._validate_unit_interval(
            cls._get_field(record, "data_quality_score"),
            "data_quality_score",
        )
        confidence = cls._validate_unit_interval(
            cls._get_field(record, "prediction_confidence"),
            "prediction_confidence",
        )
        uncertainty = cls._validate_unit_interval(
            cls._get_field(record, "uncertainty_score"),
            "uncertainty_score",
        )

        market_count = cls._get_field(record, "market_count")
        if (
            isinstance(market_count, bool)
            or not isinstance(market_count, int)
            or market_count < 0
        ):
            raise FixturePrioritisationError(
                "market_count must be a non-negative integer."
            )

        freshness_status = cls._get_field(record, "freshness_status")
        if freshness_status is None:
            freshness_status = "READY"

        if not isinstance(freshness_status, str) or not freshness_status.strip():
            raise FixturePrioritisationError(
                "freshness_status must be a non-empty string."
            )

        freshness_status = freshness_status.strip().upper()

        if freshness_status not in cls.FRESHNESS_STATUSES:
            raise FixturePrioritisationError(
                f"Unsupported freshness_status: {freshness_status!r}."
            )

        return FixturePriorityCandidate(
            fixture_id=fixture_id,
            competition=text_values["competition"],
            home_team=text_values["home_team"],
            away_team=text_values["away_team"],
            kickoff=cls._parse_kickoff(
                cls._get_field(record, "kickoff")
            ),
            data_quality_score=data_quality,
            prediction_confidence=confidence,
            market_count=market_count,
            uncertainty_score=uncertainty,
            freshness_status=freshness_status,
        )

    def _calculate_priority_score(
        self,
        candidate: FixturePriorityCandidate,
    ) -> float:
        market_availability = min(
            candidate.market_count / self.maximum_market_count,
            1.0,
        )

        score = (
            candidate.data_quality_score
            * self.DEFAULT_WEIGHTS["data_quality"]
            + candidate.prediction_confidence
            * self.DEFAULT_WEIGHTS["prediction_confidence"]
            + market_availability
            * self.DEFAULT_WEIGHTS["market_availability"]
            + (1.0 - candidate.uncertainty_score)
            * self.DEFAULT_WEIGHTS["uncertainty"]
        )

        return round(score, 6)

    def analyze(
        self,
        candidates: list[Any],
    ) -> FixturePrioritisationResult:
        if not isinstance(candidates, list):
            raise FixturePrioritisationError(
                "candidates must be provided as a list."
            )

        normalized = [
            self._normalize_candidate(candidate)
            for candidate in candidates
        ]

        fixture_ids = [candidate.fixture_id for candidate in normalized]
        if len(fixture_ids) != len(set(fixture_ids)):
            raise FixturePrioritisationError(
                "Duplicate fixture_id values are not allowed."
            )

        warnings: list[str] = []
        evaluated: list[FixturePriority] = []

        for candidate in normalized:
            reasons: list[str] = []

            blocked = candidate.freshness_status in {"BLOCKED", "NO_DATA"}

            if candidate.freshness_status == "BLOCKED":
                reasons.append(
                    "Freshness monitoring blocked this fixture's data."
                )
            elif candidate.freshness_status == "NO_DATA":
                reasons.append(
                    "No freshness assessment is available for this fixture."
                )
            elif candidate.freshness_status == "READY_WITH_WARNINGS":
                reasons.append(
                    "Freshness monitoring reported optional data warnings."
                )

            if candidate.data_quality_score < self.minimum_data_quality:
                reasons.append(
                    "Data quality is below the configured minimum."
                )

            if (
                candidate.prediction_confidence
                < self.minimum_prediction_confidence
            ):
                reasons.append(
                    "Prediction confidence is below the configured minimum."
                )

            if candidate.market_count < self.minimum_market_count:
                reasons.append(
                    "Available market count is below the configured minimum."
                )

            priority_score = self._calculate_priority_score(candidate)

            if blocked:
                status = "EXCLUDED"
            elif reasons and (
                candidate.data_quality_score < self.minimum_data_quality
                or candidate.prediction_confidence
                < self.minimum_prediction_confidence
                or candidate.market_count < self.minimum_market_count
            ):
                status = "REVIEW"
            elif priority_score < self.minimum_priority_score:
                status = "REVIEW"
                reasons.append(
                    "Overall priority score is below the configured minimum."
                )
            else:
                status = "PRIORITIZED"
                reasons.append(
                    "Fixture meets the configured evidence and priority thresholds."
                )

            if status == "REVIEW" and not reasons:
                reasons.append(
                    "Fixture requires further review before deeper analysis."
                )

            evaluated.append(
                FixturePriority(
                    fixture_id=candidate.fixture_id,
                    competition=candidate.competition,
                    home_team=candidate.home_team,
                    away_team=candidate.away_team,
                    kickoff=candidate.kickoff,
                    data_quality_score=candidate.data_quality_score,
                    prediction_confidence=candidate.prediction_confidence,
                    market_count=candidate.market_count,
                    uncertainty_score=candidate.uncertainty_score,
                    freshness_status=candidate.freshness_status,
                    priority_score=priority_score,
                    rank=0,
                    status=status,
                    reasons=tuple(reasons),
                )
            )

        evaluated.sort(
            key=lambda item: (
                item.status != "PRIORITIZED",
                -item.priority_score,
                -item.prediction_confidence,
                -item.data_quality_score,
                item.kickoff,
                item.fixture_id,
            )
        )

        ranked = tuple(
            FixturePriority(
                fixture_id=item.fixture_id,
                competition=item.competition,
                home_team=item.home_team,
                away_team=item.away_team,
                kickoff=item.kickoff,
                data_quality_score=item.data_quality_score,
                prediction_confidence=item.prediction_confidence,
                market_count=item.market_count,
                uncertainty_score=item.uncertainty_score,
                freshness_status=item.freshness_status,
                priority_score=item.priority_score,
                rank=index,
                status=item.status,
                reasons=item.reasons,
            )
            for index, item in enumerate(evaluated, start=1)
        )

        prioritised_count = sum(
            item.status == "PRIORITIZED" for item in ranked
        )
        review_count = sum(item.status == "REVIEW" for item in ranked)
        excluded_count = sum(item.status == "EXCLUDED" for item in ranked)

        if not ranked:
            overall_status = "NO_CANDIDATES"
        elif prioritised_count == len(ranked):
            overall_status = "ALL_PRIORITIZED"
        elif prioritised_count > 0:
            overall_status = "PARTIALLY_PRIORITIZED"
        elif review_count > 0:
            overall_status = "REVIEW_REQUIRED"
        else:
            overall_status = "NO_ELIGIBLE_FIXTURES"

        if review_count:
            warnings.append(
                f"{review_count} fixture(s) require further review."
            )

        if excluded_count:
            warnings.append(
                f"{excluded_count} fixture(s) were excluded by freshness status."
            )

        return FixturePrioritisationResult(
            candidates=ranked,
            candidate_count=len(ranked),
            prioritised_count=prioritised_count,
            review_count=review_count,
            excluded_count=excluded_count,
            status=overall_status,
            warnings=tuple(warnings),
        )
