
from types import SimpleNamespace

import pytest

from python.prediction.daily_betting_risk_control_engine import (
    DailyBettingRiskControlEngine,
    DailyBettingRiskControlError,
)


def make_selection(
    fixture_id="fixture_1",
    market="1X2",
    outcome="home",
    expected_value=0.10,
    confidence_score=0.80,
    proposed_stake=10.0,
):
    return SimpleNamespace(
        fixture_id=fixture_id,
        market=market,
        outcome=outcome,
        expected_value=expected_value,
        confidence_score=confidence_score,
        proposed_stake=proposed_stake,
    )


def make_portfolio(*selections):
    return SimpleNamespace(selected=list(selections))


def test_approves_valid_selection():
    engine = DailyBettingRiskControlEngine()

    result = engine.analyze(
        make_portfolio(make_selection()),
        bankroll=1000,
    )

    assert result.status == "APPROVED"
    assert result.approved_count == 1
    assert result.selections[0].approved_stake == 10.0


def test_restricts_stake_to_remaining_allowance():
    engine = DailyBettingRiskControlEngine()

    result = engine.analyze(
        make_portfolio(make_selection(proposed_stake=30)),
        bankroll=1000,
        existing_daily_stake=40,
    )

    assert result.status == "RESTRICTED"
    assert result.selections[0].status == "RESTRICTED"
    assert result.selections[0].approved_stake == 10.0
    assert result.remaining_daily_allowance == 0


def test_rejects_when_daily_allowance_is_exhausted():
    engine = DailyBettingRiskControlEngine()

    result = engine.analyze(
        make_portfolio(make_selection()),
        bankroll=1000,
        existing_daily_stake=50,
    )

    assert result.status == "NO_BET"
    assert result.rejected_count == 1
    assert result.selections[0].approved_stake == 0


def test_rejects_non_positive_expected_value():
    engine = DailyBettingRiskControlEngine()

    result = engine.analyze(
        make_portfolio(make_selection(expected_value=0)),
        bankroll=1000,
    )

    assert result.status == "NO_BET"
    assert result.rejected_count == 1


def test_rejects_stake_below_minimum():
    engine = DailyBettingRiskControlEngine()

    result = engine.analyze(
        make_portfolio(make_selection(proposed_stake=0.001)),
        bankroll=1000,
    )

    assert result.rejected_count == 1


def test_rejects_duplicate_selection():
    engine = DailyBettingRiskControlEngine()

    result = engine.analyze(
        make_portfolio(
            make_selection(),
            make_selection(),
        ),
        bankroll=1000,
    )

    assert result.approved_count == 1
    assert result.rejected_count == 1
    assert result.selections[1].status == "REJECTED"


def test_enforces_maximum_daily_selection_count():
    engine = DailyBettingRiskControlEngine(
        maximum_selections=2,
    )

    result = engine.analyze(
        make_portfolio(
            make_selection(fixture_id="f1"),
            make_selection(fixture_id="f2"),
            make_selection(fixture_id="f3"),
        ),
        bankroll=1000,
    )

    assert result.approved_count == 2
    assert result.rejected_count == 1


def test_enforces_daily_stake_percentage():
    engine = DailyBettingRiskControlEngine(
        maximum_daily_stake_percentage=0.03,
    )

    result = engine.analyze(
        make_portfolio(
            make_selection(fixture_id="f1", proposed_stake=20),
            make_selection(fixture_id="f2", proposed_stake=20),
        ),
        bankroll=1000,
    )

    assert result.approved_daily_stake == 30
    assert result.status == "RESTRICTED"
    assert result.approved_count == 2


def test_accepts_dictionary_portfolio_and_selections():
    engine = DailyBettingRiskControlEngine()

    result = engine.analyze(
        {
            "selected": [
                {
                    "fixture_id": "f1",
                    "market": "1X2",
                    "outcome": "home",
                    "expected_value": 0.10,
                    "confidence_score": 0.80,
                    "proposed_stake": 5,
                }
            ]
        },
        bankroll=1000,
    )

    assert result.approved_count == 1
    assert result.selections[0].approved_stake == 5


def test_empty_portfolio_returns_no_bet():
    engine = DailyBettingRiskControlEngine()

    result = engine.analyze(
        make_portfolio(),
        bankroll=1000,
    )

    assert result.status == "NO_BET"
    assert result.candidate_count == 0
    assert result.approved_count == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"maximum_daily_stake_percentage": 0},
        {"maximum_daily_stake_percentage": 1.1},
        {"maximum_selections": 0},
        {"minimum_stake": 0},
        {"maximum_selections": 1.5},
    ],
)
def test_rejects_invalid_configuration(kwargs):
    with pytest.raises(DailyBettingRiskControlError):
        DailyBettingRiskControlEngine(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bankroll": 0},
        {"bankroll": -100},
        {"existing_daily_stake": -1},
    ],
)
def test_rejects_invalid_bankroll_inputs(kwargs):
    engine = DailyBettingRiskControlEngine()

    arguments = {
        "bankroll": 1000,
        "existing_daily_stake": 0,
    }
    arguments.update(kwargs)

    with pytest.raises(DailyBettingRiskControlError):
        engine.analyze(make_portfolio(), **arguments)


def test_rejects_invalid_confidence():
    engine = DailyBettingRiskControlEngine()

    with pytest.raises(DailyBettingRiskControlError):
        engine.analyze(
            make_portfolio(make_selection(confidence_score=1.5)),
            bankroll=1000,
        )


def test_rejects_negative_proposed_stake():
    engine = DailyBettingRiskControlEngine()

    with pytest.raises(DailyBettingRiskControlError):
        engine.analyze(
            make_portfolio(make_selection(proposed_stake=-5)),
            bankroll=1000,
        )


def test_returns_daily_allowance_summary():
    engine = DailyBettingRiskControlEngine()

    result = engine.analyze(
        make_portfolio(make_selection(proposed_stake=10)),
        bankroll=1000,
        existing_daily_stake=5,
    )

    assert result.maximum_daily_allowance == 50
    assert result.approved_daily_stake == 10
    assert result.remaining_daily_allowance == 35
    assert result.candidate_count == 1
