
from dataclasses import dataclass

import pytest

from python.prediction.accumulator_construction_engine import (
    AccumulatorConstructionEngine,
    AccumulatorConstructionError,
)


@dataclass
class FakeOpportunity:
    fixture_id: str = "fixture_001"
    market: str = "1X2"
    outcome: str = "home_win"
    decimal_odds: float = 1.50
    model_probability: float = 0.75
    status: str = "QUALIFIED"


def make_opportunity(
    fixture_id,
    odds,
    *,
    market="1X2",
    outcome="home_win",
    probability=0.70,
    status="QUALIFIED",
):
    return FakeOpportunity(
        fixture_id=fixture_id,
        market=market,
        outcome=outcome,
        decimal_odds=odds,
        model_probability=probability,
        status=status,
    )


@pytest.fixture
def engine():
    return AccumulatorConstructionEngine()


def test_engine_initializes_with_default_configuration():
    engine = AccumulatorConstructionEngine()

    assert engine.minimum_legs == 2
    assert engine.maximum_legs == 4
    assert engine.minimum_combined_odds == 2.50
    assert engine.maximum_combined_odds == 3.00
    assert engine.maximum_accumulators == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum_legs": 1},
        {"minimum_legs": 2.5},
        {"minimum_legs": True},
        {"maximum_legs": 1},
        {"maximum_legs": 1, "minimum_legs": 2},
        {"maximum_legs": True},
        {"maximum_accumulators": 0},
        {"maximum_accumulators": True},
        {"minimum_combined_odds": 0},
        {"maximum_combined_odds": float("inf")},
        {
            "minimum_combined_odds": 3.0,
            "maximum_combined_odds": 2.5,
        },
        {
            "minimum_combined_odds": 2.5,
            "maximum_combined_odds": 2.5,
        },
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(AccumulatorConstructionError):
        AccumulatorConstructionEngine(**kwargs)


def test_non_list_opportunities_are_rejected(engine):
    with pytest.raises(AccumulatorConstructionError):
        engine.analyze(None)


def test_non_dictionary_joint_probabilities_are_rejected(engine):
    with pytest.raises(AccumulatorConstructionError):
        engine.analyze(
            [],
            joint_probabilities=[],
        )


def test_empty_opportunities_return_no_candidates(engine):
    result = engine.analyze([])

    assert result.candidate_count == 0
    assert result.valid_count == 0
    assert result.review_count == 0
    assert result.status == "NO_CANDIDATES"


def test_unqualified_opportunities_are_excluded(engine):
    opportunities = [
        make_opportunity("f1", 1.50, status="REVIEW"),
        make_opportunity("f2", 1.60, status="REJECTED"),
    ]

    result = engine.analyze(opportunities)

    assert result.candidate_count == 0
    assert result.rejected_count == 2
    assert result.status == "NO_CANDIDATES"


def test_invalid_fixture_identity_is_rejected(engine):
    opportunities = [
        make_opportunity(None, 1.50),
        make_opportunity("f2", 1.60),
    ]

    result = engine.analyze(opportunities)

    assert result.candidate_count == 1
    assert result.rejected_count == 1


@pytest.mark.parametrize(
    "odds",
    [1.0, 0, -1, float("nan"), float("inf"), True, "2.0"],
)
def test_invalid_decimal_odds_are_rejected(engine, odds):
    opportunities = [
        make_opportunity("f1", odds),
        make_opportunity("f2", 1.80),
    ]

    result = engine.analyze(opportunities)

    assert result.candidate_count == 1
    assert result.rejected_count == 1


@pytest.mark.parametrize(
    "probability",
    [0, 1, -0.1, 1.1, float("nan"), float("inf"), True, "0.7"],
)
def test_invalid_probabilities_are_rejected(engine, probability):
    opportunities = [
        make_opportunity("f1", 1.50, probability=probability),
        make_opportunity("f2", 1.80),
    ]

    result = engine.analyze(opportunities)

    assert result.candidate_count == 1
    assert result.rejected_count == 1


def test_duplicate_opportunities_are_removed(engine):
    opportunities = [
        make_opportunity("f1", 1.50),
        make_opportunity("f1", 1.50),
        make_opportunity("f2", 1.80),
    ]

    result = engine.analyze(opportunities)

    assert result.candidate_count == 2
    assert result.rejected_count == 1


def test_same_fixture_cannot_appear_twice_in_accumulator(engine):
    opportunities = [
        make_opportunity("f1", 1.50),
        make_opportunity(
            "f1",
            1.80,
            market="OVER_UNDER_2_5",
            outcome="over",
        ),
    ]

    result = engine.analyze(opportunities)

    assert result.accumulators == []
    assert result.rejected_count >= 1
    assert result.status == "NO_VALID_ACCUMULATORS"


def test_combined_odds_below_target_are_rejected(engine):
    opportunities = [
        make_opportunity("f1", 1.30),
        make_opportunity("f2", 1.50),
    ]

    result = engine.analyze(opportunities)

    assert result.accumulators == []
    assert result.rejected_count >= 1


def test_combined_odds_above_target_are_rejected(engine):
    opportunities = [
        make_opportunity("f1", 2.00),
        make_opportunity("f2", 2.00),
    ]

    result = engine.analyze(opportunities)

    assert result.accumulators == []
    assert result.rejected_count >= 1


def test_missing_joint_probability_produces_review(engine):
    opportunities = [
        make_opportunity("f1", 1.50),
        make_opportunity("f2", 1.80),
    ]

    result = engine.analyze(opportunities)

    assert result.review_count == 1
    assert result.valid_count == 0
    assert result.accumulators[0].status == "REVIEW"
    assert result.accumulators[0].joint_probability is None
    assert result.accumulators[0].expected_value is None


def test_explicit_joint_probability_validates_accumulator(engine):
    opportunities = [
        make_opportunity("f1", 1.50),
        make_opportunity("f2", 1.80),
    ]

    identity = (
        ("f1", "1X2", "home_win"),
        ("f2", "1X2", "home_win"),
    )

    result = engine.analyze(
        opportunities,
        joint_probabilities={identity: 0.45},
    )

    assert result.valid_count == 1
    assert result.review_count == 0
    assert result.status == "VALIDATED"
    assert result.accumulators[0].status == "VALIDATED"
    assert result.accumulators[0].combined_odds == pytest.approx(2.70)
    assert result.accumulators[0].joint_probability == pytest.approx(0.45)
    assert result.accumulators[0].expected_value == pytest.approx(0.215)


@pytest.mark.parametrize(
    "probability",
    [0, -0.1, 1.1, float("nan"), float("inf"), True, "0.5"],
)
def test_invalid_joint_probability_is_rejected(engine, probability):
    opportunities = [
        make_opportunity("f1", 1.50),
        make_opportunity("f2", 1.80),
    ]

    identity = (
        ("f1", "1X2", "home_win"),
        ("f2", "1X2", "home_win"),
    )

    with pytest.raises(AccumulatorConstructionError):
        engine.analyze(
            opportunities,
            joint_probabilities={identity: probability},
        )


def test_joint_probability_above_one_is_rejected(engine):
    opportunities = [
        make_opportunity("f1", 1.50),
        make_opportunity("f2", 1.80),
    ]

    identity = (
        ("f1", "1X2", "home_win"),
        ("f2", "1X2", "home_win"),
    )

    with pytest.raises(AccumulatorConstructionError):
        engine.analyze(
            opportunities,
            joint_probabilities={identity: 1.01},
        )


def test_multiple_accumulators_are_limited():
    engine = AccumulatorConstructionEngine(
        minimum_legs=2,
        maximum_legs=2,
        maximum_accumulators=2,
    )

    opportunities = [
        make_opportunity("f1", 1.50),
        make_opportunity("f2", 1.60),
        make_opportunity("f3", 1.70),
        make_opportunity("f4", 1.80),
    ]

    result = engine.analyze(opportunities)

    assert len(result.accumulators) <= 2


def test_maximum_leg_count_is_respected():
    engine = AccumulatorConstructionEngine(
        minimum_legs=2,
        maximum_legs=2,
    )

    opportunities = [
        make_opportunity("f1", 1.50),
        make_opportunity("f2", 1.60),
        make_opportunity("f3", 1.70),
    ]

    result = engine.analyze(opportunities)

    assert all(len(item.legs) == 2 for item in result.accumulators)


def test_dictionary_opportunities_are_supported(engine):
    opportunities = [
        {
            "fixture_id": "f1",
            "market": "1X2",
            "outcome": "home_win",
            "decimal_odds": 1.50,
            "model_probability": 0.70,
            "status": "QUALIFIED",
        },
        {
            "fixture_id": "f2",
            "market": "1X2",
            "outcome": "home_win",
            "decimal_odds": 1.80,
            "model_probability": 0.70,
            "status": "QUALIFIED",
        },
    ]

    result = engine.analyze(opportunities)

    assert result.candidate_count == 2
    assert result.review_count == 1


def test_invalid_opportunity_identity_is_rejected(engine):
    opportunities = [
        make_opportunity("f1", 1.50, market=""),
        make_opportunity("f2", 1.80),
    ]

    result = engine.analyze(opportunities)

    assert result.candidate_count == 1
    assert result.rejected_count == 1


def test_valid_and_review_accumulators_are_counted_separately():
    engine = AccumulatorConstructionEngine(
        minimum_legs=2,
        maximum_legs=2,
    )

    opportunities = [
        make_opportunity("f1", 1.50),
        make_opportunity("f2", 1.80),
        make_opportunity("f3", 1.60),
    ]

    identity = (
        ("f1", "1X2", "home_win"),
        ("f2", "1X2", "home_win"),
    )

    result = engine.analyze(
        opportunities,
        joint_probabilities={identity: 0.45},
    )

    assert result.valid_count == 1
    assert result.review_count >= 1
    assert result.status == "VALIDATED_WITH_REVIEWS"


def test_invalid_opportunity_object_is_handled(engine):
    result = engine.analyze(
        [
            None,
            make_opportunity("f2", 1.80),
        ]
    )

    assert result.candidate_count == 1
    assert result.rejected_count == 1
