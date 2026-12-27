
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from python.prediction.best_market_selection_engine import (
    BestMarketSelectionEngine,
    BestMarketSelectionError,
)


@dataclass
class FakeOpportunity:
    market: str = "1X2"
    outcome: str = "home_win"
    decimal_odds: float = 2.0
    model_probability: float = 0.60
    probability_edge: float = 0.05
    expected_value: float = 0.20
    confidence_level: str = "HIGH"
    confidence_score: float = 0.80
    historical_matches: int = 20
    model_disagreement: float = 0.05
    status: str = "QUALIFIED"


def make_screening_result(*opportunities):
    grouped = {}

    for opportunity in opportunities:
        grouped.setdefault(opportunity.market, {})
        grouped[opportunity.market][opportunity.outcome] = opportunity

    return SimpleNamespace(opportunities=grouped)


@pytest.fixture
def engine():
    return BestMarketSelectionEngine()


def test_selects_a_qualified_opportunity(engine):
    result = engine.analyze(make_screening_result(FakeOpportunity()))

    assert result.selected is not None
    assert result.selected.market == "1X2"
    assert result.selected.outcome == "home_win"
    assert result.selected.selection_status == "SELECTED"


def test_returns_one_selection_by_default(engine):
    result = engine.analyze(
        make_screening_result(
            FakeOpportunity(
                market="1X2",
                outcome="home_win",
                expected_value=0.20,
            ),
            FakeOpportunity(
                market="Over 2.5",
                outcome="over",
                expected_value=0.30,
            ),
        )
    )

    assert result.selected is not None
    assert result.selected.market == "Over 2.5"


def test_selects_highest_expected_value(engine):
    lower = FakeOpportunity(
        market="1X2",
        outcome="home_win",
        expected_value=0.10,
    )
    higher = FakeOpportunity(
        market="Over 2.5",
        outcome="over",
        expected_value=0.30,
    )

    result = engine.analyze(make_screening_result(lower, higher))

    assert result.selected is not None
    assert result.selected.market == "Over 2.5"
    assert result.selected.expected_value == pytest.approx(0.30)


def test_candidates_are_ranked(engine):
    first = FakeOpportunity(
        market="1X2",
        outcome="home_win",
        expected_value=0.30,
    )
    second = FakeOpportunity(
        market="Over 2.5",
        outcome="over",
        expected_value=0.20,
    )

    result = engine.analyze(make_screening_result(first, second))

    assert result.candidates[0].rank == 1
    assert result.candidates[1].rank == 2


def test_rejects_non_qualified_opportunity(engine):
    opportunity = FakeOpportunity(status="REVIEW")

    result = engine.analyze(make_screening_result(opportunity))

    assert result.selected is None
    assert result.eligible_count == 0
    assert result.status == "NO_SELECTION"


def test_rejects_negative_expected_value(engine):
    opportunity = FakeOpportunity(expected_value=-0.10)

    result = engine.analyze(make_screening_result(opportunity))

    assert result.selected is None


def test_rejects_zero_expected_value(engine):
    opportunity = FakeOpportunity(expected_value=0.0)

    result = engine.analyze(make_screening_result(opportunity))

    assert result.selected is None


@pytest.mark.parametrize(
    "expected_value",
    [-1.0, -0.01, 0.0, 0.019],
)
def test_rejects_expected_value_below_default_threshold(expected_value):
    engine = BestMarketSelectionEngine(minimum_expected_value=0.02)

    opportunity = FakeOpportunity(expected_value=expected_value)

    result = engine.analyze(make_screening_result(opportunity))

    assert result.selected is None


@pytest.mark.parametrize(
    "probability_edge",
    [-0.10, 0.0, 0.01, 0.019],
)
def test_rejects_probability_edge_below_default_threshold(probability_edge):
    engine = BestMarketSelectionEngine(minimum_probability_edge=0.02)

    opportunity = FakeOpportunity(probability_edge=probability_edge)

    result = engine.analyze(make_screening_result(opportunity))

    assert result.selected is None


@pytest.mark.parametrize(
    "confidence_score",
    [0.0, 0.20, 0.40, 0.549],
)
def test_rejects_low_confidence(confidence_score):
    engine = BestMarketSelectionEngine(minimum_confidence_score=0.55)

    opportunity = FakeOpportunity(confidence_score=confidence_score)

    result = engine.analyze(make_screening_result(opportunity))

    assert result.selected is None


def test_rejects_probability_below_configured_minimum():
    engine = BestMarketSelectionEngine(
        minimum_model_probability=0.60
    )

    opportunity = FakeOpportunity(model_probability=0.50)

    result = engine.analyze(make_screening_result(opportunity))

    assert result.selected is None


def test_rejects_excessive_model_disagreement():
    engine = BestMarketSelectionEngine(
        maximum_model_disagreement=0.15
    )

    opportunity = FakeOpportunity(model_disagreement=0.20)

    result = engine.analyze(make_screening_result(opportunity))

    assert result.selected is None


def test_accepts_values_at_configured_thresholds():
    engine = BestMarketSelectionEngine(
        minimum_expected_value=0.02,
        minimum_probability_edge=0.02,
        minimum_confidence_score=0.55,
        minimum_model_probability=0.50,
        maximum_model_disagreement=0.15,
    )

    opportunity = FakeOpportunity(
        expected_value=0.02,
        probability_edge=0.02,
        confidence_score=0.55,
        model_probability=0.50,
        model_disagreement=0.15,
    )

    result = engine.analyze(make_screening_result(opportunity))

    assert result.selected is not None
    assert result.selected.selection_status == "SELECTED"


def test_returns_no_selection_for_empty_input(engine):
    result = engine.analyze(make_screening_result())

    assert result.selected is None
    assert result.candidate_count == 0
    assert result.eligible_count == 0
    assert result.status == "NO_SELECTION"


def test_reports_candidate_counts(engine):
    qualified = FakeOpportunity()
    rejected = FakeOpportunity(
        market="Over 2.5",
        outcome="over",
        status="REJECTED",
    )
    review = FakeOpportunity(
        market="BTTS",
        outcome="yes",
        status="REVIEW",
    )

    result = engine.analyze(
        make_screening_result(qualified, rejected, review)
    )

    assert result.candidate_count == 3
    assert result.eligible_count == 1
    assert result.rejected_count == 2


def test_selects_only_qualified_candidate_when_mixed(engine):
    qualified = FakeOpportunity(
        market="1X2",
        outcome="home_win",
        expected_value=0.10,
    )
    rejected = FakeOpportunity(
        market="BTTS",
        outcome="yes",
        expected_value=0.50,
        status="REJECTED",
    )

    result = engine.analyze(
        make_screening_result(qualified, rejected)
    )

    assert result.selected is not None
    assert result.selected.market == "1X2"


def test_confidence_breaks_expected_value_tie(engine):
    first = FakeOpportunity(
        market="1X2",
        outcome="home_win",
        expected_value=0.20,
        confidence_score=0.60,
    )
    second = FakeOpportunity(
        market="Over 2.5",
        outcome="over",
        expected_value=0.20,
        confidence_score=0.90,
    )

    result = engine.analyze(make_screening_result(first, second))

    assert result.selected is not None
    assert result.selected.market == "Over 2.5"


def test_probability_edge_breaks_tie_after_confidence(engine):
    first = FakeOpportunity(
        market="1X2",
        outcome="home_win",
        expected_value=0.20,
        confidence_score=0.80,
        probability_edge=0.03,
    )
    second = FakeOpportunity(
        market="Over 2.5",
        outcome="over",
        expected_value=0.20,
        confidence_score=0.80,
        probability_edge=0.08,
    )

    result = engine.analyze(make_screening_result(first, second))

    assert result.selected is not None
    assert result.selected.market == "Over 2.5"


def test_model_probability_breaks_tie(engine):
    first = FakeOpportunity(
        market="1X2",
        outcome="home_win",
        expected_value=0.20,
        confidence_score=0.80,
        probability_edge=0.05,
        model_probability=0.60,
    )
    second = FakeOpportunity(
        market="Over 2.5",
        outcome="over",
        expected_value=0.20,
        confidence_score=0.80,
        probability_edge=0.05,
        model_probability=0.70,
    )

    result = engine.analyze(make_screening_result(first, second))

    assert result.selected is not None
    assert result.selected.market == "Over 2.5"


def test_lower_model_disagreement_breaks_tie(engine):
    first = FakeOpportunity(
        market="1X2",
        outcome="home_win",
        expected_value=0.20,
        confidence_score=0.80,
        probability_edge=0.05,
        model_probability=0.60,
        model_disagreement=0.10,
    )
    second = FakeOpportunity(
        market="Over 2.5",
        outcome="over",
        expected_value=0.20,
        confidence_score=0.80,
        probability_edge=0.05,
        model_probability=0.60,
        model_disagreement=0.02,
    )

    result = engine.analyze(make_screening_result(first, second))

    assert result.selected is not None
    assert result.selected.market == "Over 2.5"


@pytest.mark.parametrize(
    "maximum_selections",
    [0, -1, 1.5, True],
)
def test_rejects_invalid_maximum_selections(maximum_selections):
    with pytest.raises(BestMarketSelectionError):
        BestMarketSelectionEngine(
            maximum_selections=maximum_selections
        )


@pytest.mark.parametrize(
    "configuration",
    [
        {"minimum_expected_value": -0.01},
        {"minimum_probability_edge": -0.01},
        {"minimum_confidence_score": 1.1},
        {"minimum_model_probability": 1.1},
        {"maximum_model_disagreement": -0.01},
    ],
)
def test_rejects_invalid_threshold_configuration(configuration):
    with pytest.raises(BestMarketSelectionError):
        BestMarketSelectionEngine(**configuration)


@pytest.mark.parametrize(
    "field,value",
    [
        ("decimal_odds", 1.0),
        ("decimal_odds", 0.0),
        ("model_probability", -0.1),
        ("model_probability", 1.1),
        ("confidence_score", -0.1),
        ("confidence_score", 1.1),
        ("model_disagreement", -0.1),
        ("model_disagreement", 1.1),
    ],
)
def test_rejects_invalid_opportunity_values(engine, field, value):
    opportunity = FakeOpportunity()
    setattr(opportunity, field, value)

    with pytest.raises(BestMarketSelectionError):
        engine.analyze(make_screening_result(opportunity))


def test_rejects_non_finite_opportunity_values(engine):
    opportunity = FakeOpportunity(expected_value=float("nan"))

    with pytest.raises(BestMarketSelectionError):
        engine.analyze(make_screening_result(opportunity))


def test_rejects_negative_historical_match_count(engine):
    opportunity = FakeOpportunity(historical_matches=-1)

    with pytest.raises(BestMarketSelectionError):
        engine.analyze(make_screening_result(opportunity))


def test_rejects_boolean_historical_match_count(engine):
    opportunity = FakeOpportunity(historical_matches=True)

    with pytest.raises(BestMarketSelectionError):
        engine.analyze(make_screening_result(opportunity))


def test_result_contains_all_candidates(engine):
    first = FakeOpportunity(
        market="1X2",
        outcome="home_win",
    )
    second = FakeOpportunity(
        market="Over 2.5",
        outcome="over",
    )

    result = engine.analyze(make_screening_result(first, second))

    assert len(result.candidates) == 2
    assert result.candidate_count == 2


def test_selected_candidate_has_reasons(engine):
    result = engine.analyze(
        make_screening_result(FakeOpportunity())
    )

    assert result.selected is not None
    assert isinstance(result.selected.reasons, list)


def test_rejected_candidate_is_not_selected(engine):
    opportunity = FakeOpportunity(
        expected_value=0.01,
        status="QUALIFIED",
    )

    result = engine.analyze(make_screening_result(opportunity))

    assert result.selected is None
    assert result.status == "NO_SELECTION"
