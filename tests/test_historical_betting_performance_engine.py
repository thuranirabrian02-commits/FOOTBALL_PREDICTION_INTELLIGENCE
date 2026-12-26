
import pytest

from python.prediction.historical_betting_performance_engine import (
    HistoricalBettingPerformanceEngine,
    HistoricalBettingPerformanceError,
)


@pytest.fixture
def engine():
    return HistoricalBettingPerformanceEngine(
        minimum_required_bets=3
    )


def make_bet(
    bet_id,
    settlement="WON",
    stake=10,
    odds=2.0,
    market="1X2",
    status="SETTLED",
):
    return {
        "bet_id": bet_id,
        "fixture_id": f"fixture_{bet_id}",
        "market": market,
        "outcome": "home",
        "status": status,
        "decimal_odds": odds,
        "stake": stake,
        "settlement": settlement if status == "SETTLED" else None,
    }


def test_calculates_overall_performance(engine):
    result = engine.analyze([
        make_bet("1", "WON", 10, 2.0),
        make_bet("2", "LOST", 10, 2.0),
        make_bet("3", "WON", 10, 3.0),
    ])

    assert result.wins == 2
    assert result.losses == 1
    assert result.voids == 0
    assert result.total_stake == 30
    assert result.decisive_stake == 30
    assert result.total_returned == 50
    assert result.profit_loss == 20
    assert result.roi == pytest.approx(20 / 30)
    assert result.hit_rate == pytest.approx(2 / 3)
    assert result.loss_rate == pytest.approx(1 / 3)



def test_void_bets_are_excluded_from_roi_denominator(engine):
    result = engine.analyze([
        make_bet("1", "WON", 10, 2.0),
        make_bet("2", "VOID", 20, 2.0),
        make_bet("3", "LOST", 10, 2.0),
    ])

    assert result.total_stake == 40
    assert result.decisive_stake == 20
    assert result.total_returned == 40
    assert result.profit_loss == 0
    assert result.roi == 0
    assert result.wins == 1
    assert result.losses == 1
    assert result.voids == 1



def test_calculates_average_win_and_loss(engine):
    result = engine.analyze([
        make_bet("1", "WON", 10, 2.0),
        make_bet("2", "WON", 20, 2.0),
        make_bet("3", "LOST", 10, 2.0),
    ])

    assert result.average_winning_profit == 15
    assert result.average_losing_loss == 10


def test_calculates_longest_streaks(engine):
    result = engine.analyze([
        make_bet("1", "WON"),
        make_bet("2", "WON"),
        make_bet("3", "LOST"),
        make_bet("4", "LOST"),
        make_bet("5", "LOST"),
        make_bet("6", "WON"),
    ])

    assert result.longest_winning_streak == 2
    assert result.longest_losing_streak == 3


def test_void_does_not_break_streak(engine):
    result = engine.analyze([
        make_bet("1", "WON"),
        make_bet("2", "VOID"),
        make_bet("3", "WON"),
    ])

    assert result.longest_winning_streak == 2


def test_ignores_unsettled_records(engine):
    result = engine.analyze([
        make_bet("1", "WON"),
        make_bet("2", status="PLACED"),
        make_bet("3", status="APPROVED"),
        make_bet("4", status="CANCELLED"),
    ])

    assert result.record_count == 4
    assert result.settled_count == 1
    assert result.wins == 1
    assert result.total_stake == 10
    assert result.status == "INSUFFICIENT_DATA"


def test_groups_performance_by_market(engine):
    result = engine.analyze([
        make_bet("1", "WON", market="1X2"),
        make_bet("2", "LOST", market="1X2"),
        make_bet("3", "WON", market="Over 2.5"),
    ])

    assert set(result.market_performance) == {"1X2", "Over 2.5"}
    assert result.market_performance["1X2"].wins == 1
    assert result.market_performance["1X2"].losses == 1
    assert result.market_performance["Over 2.5"].wins == 1


def test_groups_performance_by_odds_range(engine):
    result = engine.analyze([
        make_bet("1", "WON", odds=1.80),
        make_bet("2", "LOST", odds=2.20),
        make_bet("3", "WON", odds=2.70),
        make_bet("4", "LOST", odds=3.50),
    ])

    assert "1_50_to_1_99" in result.odds_range_performance
    assert "2_00_to_2_49" in result.odds_range_performance
    assert "2_50_to_2_99" in result.odds_range_performance
    assert "3_00_to_4_99" in result.odds_range_performance


def test_marks_sufficient_sample(engine):
    result = engine.analyze([
        make_bet("1", "WON"),
        make_bet("2", "LOST"),
        make_bet("3", "WON"),
    ])

    assert result.sample_sufficient is True
    assert result.status == "PERFORMANCE_AVAILABLE"


def test_marks_insufficient_sample(engine):
    result = engine.analyze([
        make_bet("1", "WON"),
        make_bet("2", "LOST"),
    ])

    assert result.sample_sufficient is False
    assert result.status == "INSUFFICIENT_DATA"


def test_empty_records(engine):
    result = engine.analyze([])

    assert result.status == "NO_SETTLED_BETS"
    assert result.record_count == 0
    assert result.settled_count == 0
    assert result.profit_loss == 0


def test_rejects_duplicate_bet_ids(engine):
    with pytest.raises(HistoricalBettingPerformanceError):
        engine.analyze([
            make_bet("duplicate"),
            make_bet("duplicate"),
        ])


def test_rejects_invalid_status(engine):
    with pytest.raises(HistoricalBettingPerformanceError):
        engine.analyze([
            make_bet("1", status="UNKNOWN")
        ])


def test_rejects_invalid_settlement(engine):
    bet = make_bet("1")
    bet["settlement"] = "PENDING"

    with pytest.raises(HistoricalBettingPerformanceError):
        engine.analyze([bet])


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
    with pytest.raises(HistoricalBettingPerformanceError):
        engine.analyze([
            make_bet("1", stake=stake, odds=odds)
        ])


def test_rejects_non_list_input(engine):
    with pytest.raises(HistoricalBettingPerformanceError):
        engine.analyze(())


def test_rejects_invalid_minimum_required_bets():
    with pytest.raises(HistoricalBettingPerformanceError):
        HistoricalBettingPerformanceEngine(
            minimum_required_bets=0
        )
