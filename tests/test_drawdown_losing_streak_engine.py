
from types import SimpleNamespace

import pytest

from python.prediction.drawdown_losing_streak_engine import (
    DrawdownLosingStreakEngine,
    DrawdownLosingStreakError,
)


def make_bet(
    bet_id,
    settlement,
    stake=10,
    odds=2.0,
    status="SETTLED",
):
    return SimpleNamespace(
        bet_id=bet_id,
        status=status,
        settlement=settlement,
        stake=stake,
        decimal_odds=odds,
    )


@pytest.fixture
def engine():
    return DrawdownLosingStreakEngine()


def test_empty_history_preserves_starting_bankroll(engine):
    result = engine.analyze([], starting_bankroll=1000)

    assert result.starting_bankroll == 1000
    assert result.ending_bankroll == 1000
    assert result.peak_bankroll == 1000
    assert result.current_drawdown_amount == 0
    assert result.maximum_drawdown_amount == 0
    assert result.settled_bet_count == 0
    assert result.risk_status == "NORMAL"


def test_calculates_bankroll_after_win_loss_and_void(engine):
    bets = [
        make_bet("1", "WON", 10, 2.0),
        make_bet("2", "LOST", 20, 2.0),
        make_bet("3", "VOID", 15, 2.0),
    ]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.ending_bankroll == 990
    assert result.wins == 1
    assert result.losses == 1
    assert result.voids == 1
    assert result.settled_bet_count == 3


def test_calculates_current_and_maximum_drawdown(engine):
    bets = [
        make_bet("1", "WON", 100, 2.0),
        make_bet("2", "LOST", 50, 2.0),
        make_bet("3", "LOST", 30, 2.0),
    ]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.ending_bankroll == 1020
    assert result.peak_bankroll == 1100
    assert result.current_drawdown_amount == 80
    assert result.current_drawdown_percentage == pytest.approx(
        80 / 1100
    )
    assert result.maximum_drawdown_amount == 80
    assert result.maximum_drawdown_percentage == pytest.approx(
        80 / 1100
    )


def test_recovered_bankroll_has_zero_current_drawdown(engine):
    bets = [
        make_bet("1", "WON", 100, 2.0),
        make_bet("2", "LOST", 100, 2.0),
        make_bet("3", "WON", 100, 2.0),
    ]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.ending_bankroll == 1100
    assert result.peak_bankroll == 1100
    assert result.current_drawdown_amount == 0
    assert result.current_drawdown_percentage == 0
    assert result.maximum_drawdown_amount == 100


def test_calculates_current_and_longest_losing_streak(engine):
    bets = [
        make_bet("1", "LOST"),
        make_bet("2", "LOST"),
        make_bet("3", "WON"),
        make_bet("4", "LOST"),
        make_bet("5", "LOST"),
        make_bet("6", "LOST"),
    ]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.current_losing_streak == 3
    assert result.longest_losing_streak == 3
    assert result.risk_status == "WARNING"


def test_win_resets_current_losing_streak(engine):
    bets = [
        make_bet("1", "LOST"),
        make_bet("2", "LOST"),
        make_bet("3", "WON"),
    ]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.current_losing_streak == 0
    assert result.longest_losing_streak == 2


def test_void_does_not_break_losing_streak(engine):
    bets = [
        make_bet("1", "LOST"),
        make_bet("2", "VOID"),
        make_bet("3", "LOST"),
    ]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.current_losing_streak == 2
    assert result.longest_losing_streak == 2


def test_three_consecutive_losses_trigger_warning(engine):
    bets = [make_bet(str(i), "LOST") for i in range(1, 4)]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.current_losing_streak == 3
    assert result.risk_status == "WARNING"


def test_five_consecutive_losses_trigger_restricted(engine):
    bets = [make_bet(str(i), "LOST") for i in range(1, 6)]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.current_losing_streak == 5
    assert result.risk_status == "RESTRICTED"


def test_seven_consecutive_losses_trigger_stop(engine):
    bets = [make_bet(str(i), "LOST") for i in range(1, 8)]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.current_losing_streak == 7
    assert result.risk_status == "STOP"


def test_drawdown_warning_threshold(engine):
    bets = [make_bet("1", "LOST", stake=50)]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.current_drawdown_percentage == pytest.approx(0.05)
    assert result.risk_status == "WARNING"


def test_drawdown_restricted_threshold(engine):
    bets = [make_bet("1", "LOST", stake=100)]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.current_drawdown_percentage == pytest.approx(0.10)
    assert result.risk_status == "RESTRICTED"


def test_drawdown_stop_threshold(engine):
    bets = [make_bet("1", "LOST", stake=150)]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.current_drawdown_percentage == pytest.approx(0.15)
    assert result.risk_status == "STOP"


def test_highest_risk_condition_takes_precedence(engine):
    bets = [make_bet(str(i), "LOST") for i in range(1, 8)]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.risk_status == "STOP"


def test_unsettled_records_do_not_change_bankroll(engine):
    bets = [
        make_bet("1", "WON", status="APPROVED"),
        make_bet("2", "LOST", status="PLACED"),
        make_bet("3", "LOST", status="CANCELLED"),
    ]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert result.ending_bankroll == 1000
    assert result.settled_bet_count == 0
    assert result.wins == 0
    assert result.losses == 0


def test_equity_curve_tracks_each_settled_bet(engine):
    bets = [
        make_bet("1", "WON", 10, 2.0),
        make_bet("2", "LOST", 5, 2.0),
    ]

    result = engine.analyze(bets, starting_bankroll=1000)

    assert len(result.equity_curve) == 2
    assert result.equity_curve[0].bankroll == 1010
    assert result.equity_curve[1].bankroll == 1005
    assert result.equity_curve[1].peak_bankroll == 1010
    assert result.equity_curve[1].drawdown_amount == 5


def test_rejects_non_list_input(engine):
    with pytest.raises(DrawdownLosingStreakError):
        engine.analyze(None, starting_bankroll=1000)


@pytest.mark.parametrize("bankroll", [0, -100, float("inf"), float("nan")])
def test_rejects_invalid_starting_bankroll(engine, bankroll):
    with pytest.raises(DrawdownLosingStreakError):
        engine.analyze([], starting_bankroll=bankroll)


def test_rejects_duplicate_bet_ids(engine):
    bets = [
        make_bet("duplicate", "WON"),
        make_bet("duplicate", "LOST"),
    ]

    with pytest.raises(DrawdownLosingStreakError):
        engine.analyze(bets, starting_bankroll=1000)


def test_rejects_invalid_settlement(engine):
    bets = [make_bet("1", "PENDING")]

    with pytest.raises(DrawdownLosingStreakError):
        engine.analyze(bets, starting_bankroll=1000)


@pytest.mark.parametrize(
    "stake,odds",
    [
        (0, 2.0),
        (-10, 2.0),
        (10, 1.0),
        (10, 0),
        (float("inf"), 2.0),
        (10, float("nan")),
    ],
)
def test_rejects_invalid_stake_or_odds(engine, stake, odds):
    bets = [make_bet("1", "WON", stake, odds)]

    with pytest.raises(DrawdownLosingStreakError):
        engine.analyze(bets, starting_bankroll=1000)


def test_rejects_invalid_drawdown_thresholds():
    with pytest.raises(DrawdownLosingStreakError):
        DrawdownLosingStreakEngine(
            warning_drawdown_percentage=0.10,
            restricted_drawdown_percentage=0.05,
            stop_drawdown_percentage=0.15,
        )


def test_rejects_invalid_losing_streak_thresholds():
    with pytest.raises(DrawdownLosingStreakError):
        DrawdownLosingStreakEngine(
            warning_losing_streak=5,
            restricted_losing_streak=3,
            stop_losing_streak=7,
        )
