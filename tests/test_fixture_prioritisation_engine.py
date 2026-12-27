
from datetime import datetime, timezone

import pytest

from python.fixture_analysis.fixture_prioritisation_engine import (
    FixturePrioritisationEngine,
    FixturePrioritisationError,
    FixturePriorityCandidate,
)


AS_OF_KICKOFF = "2026-12-27T15:00:00Z"


def make_candidate(
    fixture_id="101",
    competition="Premier League",
    home_team="Arsenal",
    away_team="Chelsea",
    kickoff=AS_OF_KICKOFF,
    data_quality_score=0.90,
    prediction_confidence=0.85,
    market_count=8,
    uncertainty_score=0.15,
    freshness_status="READY",
):
    return {
        "fixture_id": fixture_id,
        "competition": competition,
        "home_team": home_team,
        "away_team": away_team,
        "kickoff": kickoff,
        "data_quality_score": data_quality_score,
        "prediction_confidence": prediction_confidence,
        "market_count": market_count,
        "uncertainty_score": uncertainty_score,
        "freshness_status": freshness_status,
    }


def test_prioritizes_high_quality_fixture():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([make_candidate()])

    assert result.candidate_count == 1
    assert result.prioritised_count == 1
    assert result.review_count == 0
    assert result.excluded_count == 0
    assert result.candidates[0].status == "PRIORITIZED"
    assert result.candidates[0].rank == 1
    assert result.status == "ALL_PRIORITIZED"


def test_calculates_priority_score_using_configured_weights():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(
            data_quality_score=1.0,
            prediction_confidence=1.0,
            market_count=10,
            uncertainty_score=0.0,
        )
    ])

    assert result.candidates[0].priority_score == 1.0


def test_market_count_is_capped_at_maximum_for_scoring():
    engine = FixturePrioritisationEngine(maximum_market_count=10)

    first = engine.analyze([
        make_candidate(market_count=10)
    ])
    second = engine.analyze([
        make_candidate(market_count=20)
    ])

    assert (
        first.candidates[0].priority_score
        == second.candidates[0].priority_score
    )


def test_higher_uncertainty_reduces_priority_score():
    engine = FixturePrioritisationEngine()

    low_uncertainty = engine.analyze([
        make_candidate(uncertainty_score=0.10)
    ])
    high_uncertainty = engine.analyze([
        make_candidate(uncertainty_score=0.90)
    ])

    assert (
        low_uncertainty.candidates[0].priority_score
        > high_uncertainty.candidates[0].priority_score
    )


def test_higher_data_quality_increases_priority_score():
    engine = FixturePrioritisationEngine()

    high = engine.analyze([
        make_candidate(data_quality_score=0.95)
    ])
    low = engine.analyze([
        make_candidate(data_quality_score=0.55)
    ])

    assert (
        high.candidates[0].priority_score
        > low.candidates[0].priority_score
    )


def test_higher_prediction_confidence_increases_priority_score():
    engine = FixturePrioritisationEngine()

    high = engine.analyze([
        make_candidate(prediction_confidence=0.95)
    ])
    low = engine.analyze([
        make_candidate(prediction_confidence=0.45)
    ])

    assert (
        high.candidates[0].priority_score
        > low.candidates[0].priority_score
    )


def test_more_available_markets_increases_priority_score():
    engine = FixturePrioritisationEngine()

    high = engine.analyze([
        make_candidate(market_count=10)
    ])
    low = engine.analyze([
        make_candidate(market_count=2)
    ])

    assert (
        high.candidates[0].priority_score
        > low.candidates[0].priority_score
    )


def test_ranks_highest_priority_first():
    engine = FixturePrioritisationEngine()

    candidates = [
        make_candidate(
            fixture_id="1",
            data_quality_score=0.60,
            prediction_confidence=0.50,
            market_count=2,
            uncertainty_score=0.70,
        ),
        make_candidate(
            fixture_id="2",
            data_quality_score=0.95,
            prediction_confidence=0.90,
            market_count=10,
            uncertainty_score=0.10,
        ),
        make_candidate(
            fixture_id="3",
            data_quality_score=0.80,
            prediction_confidence=0.75,
            market_count=6,
            uncertainty_score=0.30,
        ),
    ]

    result = engine.analyze(candidates)

    assert result.candidates[0].fixture_id == "2"
    assert result.candidates[0].rank == 1
    assert result.candidates[1].rank == 2
    assert result.candidates[2].rank == 3


def test_low_data_quality_requires_review():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(data_quality_score=0.30)
    ])

    assert result.review_count == 1
    assert result.candidates[0].status == "REVIEW"
    assert any("Data quality" in reason for reason in result.candidates[0].reasons)


def test_low_prediction_confidence_requires_review():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(prediction_confidence=0.20)
    ])

    assert result.review_count == 1
    assert result.candidates[0].status == "REVIEW"


def test_insufficient_market_count_requires_review():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(market_count=0)
    ])

    assert result.review_count == 1
    assert result.candidates[0].status == "REVIEW"


def test_low_overall_priority_score_requires_review():
    engine = FixturePrioritisationEngine(
        minimum_data_quality=0.0,
        minimum_prediction_confidence=0.0,
        minimum_market_count=0,
        minimum_priority_score=0.90,
    )

    result = engine.analyze([
        make_candidate(
            data_quality_score=0.50,
            prediction_confidence=0.50,
            market_count=2,
            uncertainty_score=0.50,
        )
    ])

    assert result.review_count == 1
    assert result.candidates[0].status == "REVIEW"
    assert any(
        "priority score" in reason.lower()
        for reason in result.candidates[0].reasons
    )


@pytest.mark.parametrize("freshness_status", ["BLOCKED", "NO_DATA"])
def test_blocked_freshness_excludes_fixture(freshness_status):
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(freshness_status=freshness_status)
    ])

    assert result.excluded_count == 1
    assert result.prioritised_count == 0
    assert result.candidates[0].status == "EXCLUDED"
    assert result.candidates[0].rank == 1


def test_freshness_warning_does_not_automatically_exclude_fixture():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(freshness_status="READY_WITH_WARNINGS")
    ])

    assert result.candidates[0].status == "PRIORITIZED"
    assert result.prioritised_count == 1
    assert any(
        "optional data warnings" in reason
        for reason in result.candidates[0].reasons
    )


def test_mixed_candidates_are_classified_correctly():
    engine = FixturePrioritisationEngine()

    candidates = [
        make_candidate(fixture_id="1"),
        make_candidate(
            fixture_id="2",
            freshness_status="BLOCKED",
        ),
        make_candidate(
            fixture_id="3",
            data_quality_score=0.20,
        ),
    ]

    result = engine.analyze(candidates)

    assert result.candidate_count == 3
    assert result.prioritised_count == 1
    assert result.review_count == 1
    assert result.excluded_count == 1
    assert result.status == "PARTIALLY_PRIORITIZED"


def test_no_candidates_returns_no_candidates_status():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([])

    assert result.candidate_count == 0
    assert result.prioritised_count == 0
    assert result.review_count == 0
    assert result.excluded_count == 0
    assert result.status == "NO_CANDIDATES"


def test_all_blocked_candidates_return_no_eligible_status():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(fixture_id="1", freshness_status="BLOCKED"),
        make_candidate(fixture_id="2", freshness_status="NO_DATA"),
    ])

    assert result.excluded_count == 2
    assert result.status == "NO_ELIGIBLE_FIXTURES"


def test_all_review_candidates_return_review_required_status():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(
            fixture_id="1",
            data_quality_score=0.20,
        ),
        make_candidate(
            fixture_id="2",
            prediction_confidence=0.20,
        ),
    ])

    assert result.review_count == 2
    assert result.status == "REVIEW_REQUIRED"


def test_rejects_duplicate_fixture_ids():
    engine = FixturePrioritisationEngine()

    with pytest.raises(FixturePrioritisationError):
        engine.analyze([
            make_candidate(fixture_id="101"),
            make_candidate(fixture_id="101"),
        ])


def test_accepts_integer_fixture_id():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(fixture_id=123)
    ])

    assert result.candidates[0].fixture_id == "123"


def test_accepts_datetime_kickoff():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(
            kickoff=datetime(
                2026, 12, 27, 15, 0, tzinfo=timezone.utc
            )
        )
    ])

    assert result.candidates[0].kickoff.tzinfo is not None


def test_accepts_naive_kickoff_as_utc():
    engine = FixturePrioritisationEngine()

    result = engine.analyze([
        make_candidate(
            kickoff=datetime(2026, 12, 27, 15, 0)
        )
    ])

    assert result.candidates[0].kickoff.tzinfo == timezone.utc


def test_accepts_candidate_dataclass():
    engine = FixturePrioritisationEngine()

    candidate = FixturePriorityCandidate(
        fixture_id="101",
        competition="Premier League",
        home_team="Arsenal",
        away_team="Chelsea",
        kickoff=AS_OF_KICKOFF,
        data_quality_score=0.90,
        prediction_confidence=0.85,
        market_count=8,
        uncertainty_score=0.15,
    )

    result = engine.analyze([candidate])

    assert result.prioritised_count == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("fixture_id", ""),
        ("fixture_id", None),
        ("competition", ""),
        ("home_team", ""),
        ("away_team", ""),
        ("kickoff", "invalid-date"),
        ("kickoff", None),
        ("freshness_status", "UNKNOWN"),
    ],
)
def test_rejects_invalid_candidate_fields(field, value):
    engine = FixturePrioritisationEngine()
    candidate = make_candidate()
    candidate[field] = value

    with pytest.raises(FixturePrioritisationError):
        engine.analyze([candidate])


def test_rejects_same_home_and_away_team():
    engine = FixturePrioritisationEngine()

    with pytest.raises(FixturePrioritisationError):
        engine.analyze([
            make_candidate(
                home_team="Arsenal",
                away_team="Arsenal",
            )
        ])


@pytest.mark.parametrize(
    "field,value",
    [
        ("data_quality_score", -0.1),
        ("data_quality_score", 1.1),
        ("data_quality_score", float("nan")),
        ("prediction_confidence", -0.1),
        ("prediction_confidence", 1.1),
        ("uncertainty_score", -0.1),
        ("uncertainty_score", 1.1),
        ("uncertainty_score", True),
    ],
)
def test_rejects_invalid_score_values(field, value):
    engine = FixturePrioritisationEngine()
    candidate = make_candidate()
    candidate[field] = value

    with pytest.raises(FixturePrioritisationError):
        engine.analyze([candidate])


@pytest.mark.parametrize(
    "market_count",
    [-1, 1.5, True, None],
)
def test_rejects_invalid_market_count(market_count):
    engine = FixturePrioritisationEngine()

    with pytest.raises(FixturePrioritisationError):
        engine.analyze([
            make_candidate(market_count=market_count)
        ])


@pytest.mark.parametrize(
    "configuration",
    [
        {"minimum_data_quality": -0.1},
        {"minimum_data_quality": 1.1},
        {"minimum_prediction_confidence": -0.1},
        {"minimum_prediction_confidence": 1.1},
        {"minimum_priority_score": -0.1},
        {"minimum_priority_score": 1.1},
        {"minimum_data_quality": True},
        {"minimum_prediction_confidence": float("nan")},
    ],
)
def test_rejects_invalid_score_configuration(configuration):
    with pytest.raises(FixturePrioritisationError):
        FixturePrioritisationEngine(**configuration)


@pytest.mark.parametrize(
    "configuration",
    [
        {"minimum_market_count": -1},
        {"minimum_market_count": 1.5},
        {"minimum_market_count": True},
        {"maximum_market_count": 0},
        {"maximum_market_count": 1.5},
        {"maximum_market_count": True},
        {
            "minimum_market_count": 5,
            "maximum_market_count": 4,
        },
    ],
)
def test_rejects_invalid_market_configuration(configuration):
    with pytest.raises(FixturePrioritisationError):
        FixturePrioritisationEngine(**configuration)


@pytest.mark.parametrize(
    "candidates",
    [None, {}, "invalid", 123],
)
def test_rejects_invalid_candidates_container(candidates):
    engine = FixturePrioritisationEngine()

    with pytest.raises(FixturePrioritisationError):
        engine.analyze(candidates)


def test_tie_breaking_is_deterministic():
    engine = FixturePrioritisationEngine()

    candidates = [
        make_candidate(
            fixture_id="B",
            home_team="Team B",
            away_team="Team C",
        ),
        make_candidate(
            fixture_id="A",
            home_team="Team A",
            away_team="Team C",
        ),
    ]

    result = engine.analyze(candidates)

    assert [item.fixture_id for item in result.candidates] == ["A", "B"]


def test_rank_is_sequential_for_all_candidates():
    engine = FixturePrioritisationEngine()

    candidates = [
        make_candidate(fixture_id="1"),
        make_candidate(fixture_id="2", freshness_status="BLOCKED"),
        make_candidate(fixture_id="3", data_quality_score=0.20),
    ]

    result = engine.analyze(candidates)

    assert [item.rank for item in result.candidates] == [1, 2, 3]
