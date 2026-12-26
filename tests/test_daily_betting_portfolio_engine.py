
from types import SimpleNamespace

import pytest

from python.prediction.daily_betting_portfolio_engine import (
    DailyBettingPortfolioEngine,
    DailyBettingPortfolioError,
    PortfolioCandidate,
)


def make_opportunity(
    *,
    status="QUALIFIED",
    market="1X2",
    outcome="home",
    odds=2.0,
    probability=0.60,
    edge=0.05,
    ev=0.20,
    confidence=0.80,
):
    return SimpleNamespace(
        status=status,
        market=market,
        outcome=outcome,
        decimal_odds=odds,
        model_probability=probability,
        probability_edge=edge,
        expected_value=ev,
        confidence_score=confidence,
    )


def make_candidate(
    fixture_id,
    **kwargs,
):
    return PortfolioCandidate(
        fixture_id=fixture_id,
        opportunity=make_opportunity(**kwargs),
    )


def test_selects_qualified_candidate():
    engine = DailyBettingPortfolioEngine()

    result = engine.analyze([
        make_candidate("fixture-1"),
    ])

    assert result.selected_count == 1
    assert result.status == "PORTFOLIO_READY"
    assert result.selected[0].status == "SELECTED"


@pytest.mark.parametrize(
    "status",
    ["REVIEW", "REJECTED", None],
)
def test_rejects_non_qualified_opportunities(status):
    engine = DailyBettingPortfolioEngine()

    result = engine.analyze([
        make_candidate("fixture-1", status=status),
    ])

    assert result.selected_count == 0
    assert result.status == "NO_BET"
    assert result.excluded_count == 1


def test_ranks_highest_expected_value_first():
    engine = DailyBettingPortfolioEngine()

    candidates = [
        make_candidate(
            "fixture-1",
            ev=0.10,
        ),
        make_candidate(
            "fixture-2",
            ev=0.30,
        ),
        make_candidate(
            "fixture-3",
            ev=0.20,
        ),
    ]

    result = engine.analyze(candidates)

    assert result.selected[0].fixture_id == "fixture-2"
    assert result.selected[1].fixture_id == "fixture-3"
    assert result.selected[2].fixture_id == "fixture-1"


def test_respects_maximum_daily_selections():
    engine = DailyBettingPortfolioEngine(
        maximum_selections=2,
    )

    candidates = [
        make_candidate("fixture-1", ev=0.30),
        make_candidate("fixture-2", ev=0.20),
        make_candidate("fixture-3", ev=0.10),
    ]

    result = engine.analyze(candidates)

    assert result.selected_count == 2
    assert result.excluded_count == 1


def test_respects_maximum_selections_per_fixture():
    engine = DailyBettingPortfolioEngine(
        maximum_selections_per_fixture=1,
    )

    candidates = [
        make_candidate(
            "fixture-1",
            market="1X2",
            outcome="home",
            ev=0.30,
        ),
        make_candidate(
            "fixture-1",
            market="BTTS",
            outcome="yes",
            ev=0.20,
        ),
    ]

    result = engine.analyze(candidates)

    assert result.selected_count == 1
    assert result.selected[0].market == "1X2"
    assert result.excluded_count == 1


def test_removes_exact_duplicate_selections():
    engine = DailyBettingPortfolioEngine()

    candidates = [
        make_candidate("fixture-1"),
        make_candidate("fixture-1"),
    ]

    result = engine.analyze(candidates)

    assert result.selected_count == 1
    assert result.excluded_count == 1
    assert result.excluded[0]["reason"] == "Duplicate selection."


def test_rejects_low_expected_value():
    engine = DailyBettingPortfolioEngine(
        minimum_expected_value=0.05,
    )

    result = engine.analyze([
        make_candidate("fixture-1", ev=0.03),
    ])

    assert result.selected_count == 0
    assert result.excluded_count == 1


def test_rejects_low_confidence():
    engine = DailyBettingPortfolioEngine(
        minimum_confidence_score=0.70,
    )

    result = engine.analyze([
        make_candidate(
            "fixture-1",
            confidence=0.60,
        ),
    ])

    assert result.selected_count == 0


def test_rejects_low_probability_edge():
    engine = DailyBettingPortfolioEngine(
        minimum_probability_edge=0.05,
    )

    result = engine.analyze([
        make_candidate(
            "fixture-1",
            edge=0.02,
        ),
    ])

    assert result.selected_count == 0


def test_returns_no_bet_for_empty_candidates():
    engine = DailyBettingPortfolioEngine()

    result = engine.analyze([])

    assert result.status == "NO_BET"
    assert result.selected_count == 0
    assert result.candidate_count == 0


def test_accepts_dictionary_candidate():
    engine = DailyBettingPortfolioEngine()

    candidate = {
        "fixture_id": "fixture-1",
        "opportunity": make_opportunity(),
    }

    result = engine.analyze([candidate])

    assert result.selected_count == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"maximum_selections": 0},
        {"maximum_selections": -1},
        {"maximum_selections_per_fixture": 0},
        {"minimum_confidence_score": 1.5},
        {"minimum_probability_edge": -0.1},
        {"minimum_expected_value": -0.1},
    ],
)
def test_invalid_configuration_raises(kwargs):
    with pytest.raises(DailyBettingPortfolioError):
        DailyBettingPortfolioEngine(**kwargs)


def test_rejects_invalid_candidate_fixture_id():
    engine = DailyBettingPortfolioEngine()

    candidate = PortfolioCandidate(
        fixture_id="",
        opportunity=make_opportunity(),
    )

    with pytest.raises(DailyBettingPortfolioError):
        engine.analyze([candidate])


def test_rejects_invalid_odds():
    engine = DailyBettingPortfolioEngine()

    with pytest.raises(DailyBettingPortfolioError):
        engine.analyze([
            make_candidate("fixture-1", odds=1.0),
        ])


def test_rejects_invalid_probability():
    engine = DailyBettingPortfolioEngine()

    with pytest.raises(DailyBettingPortfolioError):
        engine.analyze([
            make_candidate(
                "fixture-1",
                probability=1.5,
            ),
        ])


def test_result_contains_ranked_selection_details():
    engine = DailyBettingPortfolioEngine()

    result = engine.analyze([
        make_candidate("fixture-1"),
    ])

    summary = result.summary()

    assert summary["selected_count"] == 1
    assert summary["selected"][0]["rank"] == 1
    assert summary["selected"][0]["fixture_id"] == "fixture-1"
