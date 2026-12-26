
from types import SimpleNamespace

import pytest

from python.prediction.market_specific_performance_engine import (
    MarketSpecificPerformanceEngine,
    MarketSpecificPerformanceError,
)


def make_bet(
    bet_id,
    market="1X2",
    settlement="WON",
    stake=10,
    odds=2.0,
    status="SETTLED",
):
    return SimpleNamespace(
        bet_id=bet_id,
        market=market,
        settlement=settlement,
        stake=stake,
        decimal_odds=odds,
        status=status,
    )


@pytest.fixture
def engine():
    return MarketSpecificPerformanceEngine(
        minimum_required_bets=3
    )


def test_groups_bets_by_market(engine):
    result = engine.analyze([
        make_bet("1", "1X2", "WON"),
        make_bet("2", "1X2", "LOST"),
        make_bet("3", "Over 2.5", "WON"),
    ])

    assert result.market_count == 2
    assert result.market_results["1X2"].record_count == 2
    assert result.market_results["Over 2.5"].record_count == 1


def test_calculates_market_profit_and_roi(engine):
    result = engine.analyze([
        make_bet("1", settlement="WON", stake=10, odds=2.0),
        make_bet("2", settlement="LOST", stake=10, odds=2.0),
        make_bet("3", settlement="WON", stake=20, odds=3.0),
    ])

    market = result.market_results["1X2"]

    assert market.wins == 2
    assert market.losses == 1
    assert market.decisive_stake == 40
    assert market.gross_profit == 50
    assert market.gross_loss == 10
    assert market.profit_loss == 40
    assert market.roi == pytest.approx(1.0)


def test_calculates_hit_rate(engine):
    result = engine.analyze([
        make_bet("1", settlement="WON"),
        make_bet("2", settlement="WON"),
        make_bet("3", settlement="LOST"),
    ])

    market = result.market_results["1X2"]

    assert market.hit_rate == pytest.approx(2 / 3)


def test_calculates_average_winning_odds(engine):
    result = engine.analyze([
        make_bet("1", settlement="WON", odds=2.0),
        make_bet("2", settlement="WON", odds=4.0),
        make_bet("3", settlement="LOST", odds=3.0),
    ])

    market = result.market_results["1X2"]

    assert market.average_winning_odds == 3.0
    assert market.average_decisive_odds == 3.0


def test_calculates_profit_factor(engine):
    result = engine.analyze([
        make_bet("1", settlement="WON", stake=10, odds=3.0),
        make_bet("2", settlement="LOST", stake=10, odds=2.0),
    ])

    market = result.market_results["1X2"]

    assert market.gross_profit == 20
    assert market.gross_loss == 10
    assert market.profit_factor == 2.0


def test_profit_factor_is_none_without_losses(engine):
    result = engine.analyze([
        make_bet("1", settlement="WON"),
        make_bet("2", settlement="WON"),
    ])

    assert result.market_results["1X2"].profit_factor is None


def test_void_bets_are_excluded_from_roi_denominator(engine):
    result = engine.analyze([
        make_bet("1", settlement="WON", stake=10, odds=2.0),
        make_bet("2", settlement="VOID", stake=20, odds=2.0),
        make_bet("3", settlement="LOST", stake=10, odds=2.0),
    ])

    market = result.market_results["1X2"]

    assert market.total_stake == 40
    assert market.decisive_stake == 20
    assert market.total_returned == 40
    assert market.profit_loss == 0
    assert market.roi == 0
    assert market.voids == 1


def test_calculates_wilson_confidence_interval(engine):
    result = engine.analyze([
        make_bet("1", settlement="WON"),
        make_bet("2", settlement="WON"),
        make_bet("3", settlement="LOST"),
    ])

    market = result.market_results["1X2"]

    assert market.hit_rate_confidence_lower is not None
    assert market.hit_rate_confidence_upper is not None
    assert 0 <= market.hit_rate_confidence_lower <= market.hit_rate
    assert market.hit_rate <= market.hit_rate_confidence_upper <= 1


def test_confidence_interval_is_none_without_decisive_bets(engine):
    result = engine.analyze([
        make_bet("1", settlement="VOID"),
    ])

    market = result.market_results["1X2"]

    assert market.hit_rate_confidence_lower is None
    assert market.hit_rate_confidence_upper is None
    assert market.status == "NO_DECISIVE_BETS"


def test_marks_insufficient_market_sample(engine):
    result = engine.analyze([
        make_bet("1", settlement="WON"),
        make_bet("2", settlement="LOST"),
    ])

    market = result.market_results["1X2"]

    assert market.sample_sufficient is False
    assert market.status == "INSUFFICIENT_DATA"


def test_marks_sufficient_market_sample(engine):
    result = engine.analyze([
        make_bet("1", settlement="WON"),
        make_bet("2", settlement="LOST"),
        make_bet("3", settlement="WON"),
    ])

    market = result.market_results["1X2"]

    assert market.sample_sufficient is True
    assert market.status == "POSITIVE_HISTORICAL_RETURN"


def test_classifies_negative_historical_return(engine):
    result = engine.analyze([
        make_bet("1", settlement="LOST"),
        make_bet("2", settlement="LOST"),
        make_bet("3", settlement="WON"),
    ])

    assert result.market_results["1X2"].status == "NEGATIVE_HISTORICAL_RETURN"



def test_classifies_break_even_market(engine):
    test_engine = MarketSpecificPerformanceEngine(
        minimum_required_bets=2
    )

    result = test_engine.analyze([
        make_bet("1", settlement="WON", stake=10, odds=2.0),
        make_bet("2", settlement="LOST", stake=10, odds=2.0),
        make_bet("3", settlement="VOID", stake=10, odds=2.0),
    ])

    market = result.market_results["1X2"]

    assert market.decisive_bets == 2
    assert market.profit_loss == 0
    assert market.roi == 0
    assert market.status == "BREAK_EVEN"



def test_identifies_best_and_worst_historical_markets(engine):
    bets = []

    for i in range(3):
        bets.append(
            make_bet(
                f"good-{i}",
                market="Over 2.5",
                settlement="WON",
            )
        )
        bets.append(
            make_bet(
                f"bad-{i}",
                market="Under 2.5",
                settlement="LOST",
            )
        )

    result = engine.analyze(bets)

    assert result.best_historical_market == "Over 2.5"
    assert result.worst_historical_market == "Under 2.5"


def test_unsettled_records_are_ignored(engine):
    result = engine.analyze([
        make_bet("1", status="APPROVED"),
        make_bet("2", status="PLACED"),
        make_bet("3", status="CANCELLED"),
    ])

    assert result.market_count == 0
    assert result.settled_bet_count == 0
    assert result.status == "NO_SETTLED_MARKET_DATA"


def test_rejects_duplicate_bet_ids(engine):
    with pytest.raises(MarketSpecificPerformanceError):
        engine.analyze([
            make_bet("duplicate"),
            make_bet("duplicate"),
        ])


def test_rejects_invalid_market(engine):
    with pytest.raises(MarketSpecificPerformanceError):
        engine.analyze([
            make_bet("1", market=" "),
        ])


def test_rejects_invalid_settlement(engine):
    with pytest.raises(MarketSpecificPerformanceError):
        engine.analyze([
            make_bet("1", settlement="PENDING"),
        ])


def test_rejects_invalid_stake_or_odds(engine):
    with pytest.raises(MarketSpecificPerformanceError):
        engine.analyze([
            make_bet("1", stake=-10),
        ])


def test_rejects_non_list_input(engine):
    with pytest.raises(MarketSpecificPerformanceError):
        engine.analyze(None)


def test_rejects_invalid_minimum_required_bets():
    with pytest.raises(MarketSpecificPerformanceError):
        MarketSpecificPerformanceEngine(minimum_required_bets=0)


def test_rejects_invalid_confidence_z_score():
    with pytest.raises(MarketSpecificPerformanceError):
        MarketSpecificPerformanceEngine(confidence_z_score=0)


def test_rejects_invalid_break_even_tolerance():
    with pytest.raises(MarketSpecificPerformanceError):
        MarketSpecificPerformanceEngine(break_even_tolerance=-1)
