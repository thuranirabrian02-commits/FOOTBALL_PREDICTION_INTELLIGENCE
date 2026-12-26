
import pytest

from python.prediction.bet_execution_settlement_engine import (
    BetExecutionSettlementEngine,
    BetExecutionSettlementError,
)


@pytest.fixture
def engine():
    return BetExecutionSettlementEngine()


def make_bet(
    bet_id="bet_1",
    status="SETTLED",
    settlement="WON",
    stake=10,
    decimal_odds=2.5,
):
    return {
        "bet_id": bet_id,
        "fixture_id": "fixture_1",
        "market": "1X2",
        "outcome": "home",
        "status": status,
        "decimal_odds": decimal_odds,
        "stake": stake,
        "settlement": settlement,
    }


def test_calculates_winning_bet(engine):
    result = engine.analyze([make_bet()])

    assert result.won_count == 1
    assert result.total_staked == 10
    assert result.total_returned == 25
    assert result.total_profit_loss == 15
    assert result.return_on_stake == 1.5
    assert result.hit_rate == 1.0


def test_calculates_losing_bet(engine):
    result = engine.analyze([
        make_bet(settlement="LOST")
    ])

    assert result.lost_count == 1
    assert result.total_returned == 0
    assert result.total_profit_loss == -10
    assert result.return_on_stake == -1.0
    assert result.hit_rate == 0.0


def test_void_bet_returns_stake(engine):
    result = engine.analyze([
        make_bet(settlement="VOID")
    ])

    assert result.void_count == 1
    assert result.total_returned == 10
    assert result.total_profit_loss == 0
    assert result.hit_rate == 0


def test_approved_bet_is_not_counted_as_placed(engine):
    result = engine.analyze([
        make_bet(status="APPROVED", settlement=None)
    ])

    assert result.approved_count == 1
    assert result.placed_count == 0
    assert result.total_staked == 0
    assert result.total_profit_loss == 0


def test_placed_bet_is_pending(engine):
    result = engine.analyze([
        make_bet(status="PLACED", settlement=None)
    ])

    assert result.placed_count == 1
    assert result.pending_count == 1
    assert result.total_staked == 10
    assert result.total_profit_loss == 0
    assert result.status == "AWAITING_SETTLEMENT"


def test_cancelled_bet_is_excluded_from_totals(engine):
    result = engine.analyze([
        make_bet(status="CANCELLED", settlement=None)
    ])

    assert result.cancelled_count == 1
    assert result.total_staked == 0
    assert result.total_profit_loss == 0


def test_calculates_multiple_bets(engine):
    result = engine.analyze([
        make_bet("bet_1", settlement="WON", stake=10, decimal_odds=2),
        make_bet("bet_2", settlement="LOST", stake=5, decimal_odds=3),
        make_bet("bet_3", settlement="VOID", stake=8, decimal_odds=1.8),
    ])

    assert result.settled_count == 3
    assert result.won_count == 1
    assert result.lost_count == 1
    assert result.void_count == 1
    assert result.total_staked == 23
    assert result.total_returned == 28
    assert result.total_profit_loss == 5
    assert result.return_on_stake == pytest.approx(5 / 23)
    assert result.hit_rate == 0.5


def test_mixed_pending_and_settled_bets(engine):
    result = engine.analyze([
        make_bet("bet_1", status="SETTLED", settlement="WON"),
        make_bet("bet_2", status="PLACED", settlement=None, stake=5),
    ])

    assert result.total_staked == 15
    assert result.total_profit_loss == 15
    assert result.settled_count == 1
    assert result.pending_count == 1


def test_empty_input(engine):
    result = engine.analyze([])

    assert result.status == "NO_RECORDS"
    assert result.record_count == 0
    assert result.total_profit_loss == 0


def test_accepts_dataclass_records(engine):
    from python.prediction.bet_execution_settlement_engine import BetRecord

    bet = BetRecord(
        bet_id="bet_1",
        fixture_id="fixture_1",
        market="1X2",
        outcome="home",
        status="SETTLED",
        decimal_odds=2.0,
        stake=10,
        settlement="WON",
    )

    result = engine.analyze([bet])

    assert result.won_count == 1
    assert result.total_profit_loss == 10


def test_rejects_duplicate_bet_ids(engine):
    with pytest.raises(BetExecutionSettlementError):
        engine.analyze([
            make_bet("duplicate"),
            make_bet("duplicate"),
        ])


@pytest.mark.parametrize(
    "status,settlement",
    [
        ("UNKNOWN", None),
        ("APPROVED", "WON"),
        ("PLACED", "LOST"),
        ("CANCELLED", "VOID"),
        ("SETTLED", None),
        ("SETTLED", "PENDING"),
    ],
)
def test_rejects_invalid_status_and_settlement(
    engine,
    status,
    settlement,
):
    with pytest.raises(BetExecutionSettlementError):
        engine.analyze([
            make_bet(status=status, settlement=settlement)
        ])


@pytest.mark.parametrize(
    "stake,odds",
    [
        (-1, 2.0),
        (10, 1.0),
        (10, 0),
        (float("inf"), 2.0),
    ],
)
def test_rejects_invalid_stake_or_odds(engine, stake, odds):
    with pytest.raises(BetExecutionSettlementError):
        engine.analyze([
            make_bet(stake=stake, decimal_odds=odds)
        ])


def test_rejects_missing_bet_id(engine):
    bet = make_bet()
    bet["bet_id"] = ""

    with pytest.raises(BetExecutionSettlementError):
        engine.analyze([bet])


def test_rejects_non_list_input(engine):
    with pytest.raises(BetExecutionSettlementError):
        engine.analyze(())
