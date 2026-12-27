
import pytest

from python.prediction.automated_strategy_evaluation_engine import (
    AutomatedStrategyEvaluationEngine,
    AutomatedStrategyEvaluationError,
    AutomatedStrategyEvaluationResult,
    StrategyEvaluation,
)


@pytest.fixture
def engine():
    return AutomatedStrategyEvaluationEngine(
        minimum_settled_bets=3,
        minimum_decisive_bets=2,
        minimum_roi=0.02,
    )


def make_bet(
    strategy="Strategy A",
    settlement="WON",
    stake=10,
    odds=2.0,
    status="SETTLED",
):
    return {
        "strategy_name": strategy,
        "status": status,
        "settlement": settlement,
        "stake": stake,
        "decimal_odds": odds,
    }


def test_profitable_strategy_qualifies(engine):
    records = [
        make_bet(settlement="WON", stake=10, odds=2.0),
        make_bet(settlement="WON", stake=10, odds=2.0),
        make_bet(settlement="LOST", stake=10, odds=2.0),
    ]

    result = engine.analyze(records)

    item = result.strategies[0]

    assert item.evaluation_status == "QUALIFIED"
    assert item.profit_loss == pytest.approx(10)
    assert item.roi == pytest.approx(1 / 3)


def test_losing_strategy_is_rejected(engine):
    records = [
        make_bet(settlement="WON"),
        make_bet(settlement="LOST"),
        make_bet(settlement="LOST"),
    ]

    result = engine.analyze(records)

    assert result.strategies[0].evaluation_status == "REJECTED"


def test_insufficient_sample_requires_review(engine):
    records = [
        make_bet(settlement="WON"),
        make_bet(settlement="LOST"),
    ]

    result = engine.analyze(records)

    assert result.strategies[0].evaluation_status == "REVIEW"
    assert result.strategies[0].sample_sufficient is False


def test_strategies_are_evaluated_separately(engine):
    records = [
        make_bet(strategy="A", settlement="WON"),
        make_bet(strategy="A", settlement="WON"),
        make_bet(strategy="A", settlement="LOST"),
        make_bet(strategy="B", settlement="LOST"),
        make_bet(strategy="B", settlement="LOST"),
        make_bet(strategy="B", settlement="WON"),
    ]

    result = engine.analyze(records)

    assert result.strategy_count == 2
    assert result.strategies[0].strategy_name == "A"
    assert result.strategies[1].strategy_name == "B"
    assert result.strategies[0].evaluation_status == "QUALIFIED"
    assert result.strategies[1].evaluation_status == "REJECTED"


def test_void_bets_return_stake_but_do_not_count_as_decisive(engine):
    records = [
        make_bet(settlement="WON", stake=10, odds=2),
        make_bet(settlement="LOST", stake=10, odds=2),
        make_bet(settlement="VOID", stake=20, odds=2),
    ]

    result = engine.analyze(records)
    item = result.strategies[0]

    assert item.total_stake == pytest.approx(40)
    assert item.total_returned == pytest.approx(40)
    assert item.profit_loss == pytest.approx(0)
    assert item.decisive_bets == 2
    assert item.voids == 1


def test_pending_bets_do_not_affect_roi(engine):
    records = [
        make_bet(settlement="WON"),
        make_bet(settlement="LOST"),
        make_bet(settlement="WON"),
        make_bet(status="PLACED", settlement=None),
    ]

    result = engine.analyze(records)
    item = result.strategies[0]

    assert item.settled_bets == 3
    assert item.pending_bets == 1
    assert item.total_stake == pytest.approx(30)


def test_cancelled_bets_do_not_affect_performance(engine):
    records = [
        make_bet(settlement="WON"),
        make_bet(settlement="LOST"),
        make_bet(settlement="WON"),
        make_bet(status="CANCELLED", settlement=None),
    ]

    result = engine.analyze(records)

    assert result.strategies[0].cancelled_bets == 1
    assert result.strategies[0].settled_bets == 3


def test_win_rate_and_loss_rate(engine):
    records = [
        make_bet(settlement="WON"),
        make_bet(settlement="WON"),
        make_bet(settlement="LOST"),
    ]

    item = engine.analyze(records).strategies[0]

    assert item.win_rate == pytest.approx(2 / 3)
    assert item.loss_rate == pytest.approx(1 / 3)


def test_average_odds(engine):
    records = [
        make_bet(settlement="WON", odds=2.0),
        make_bet(settlement="LOST", odds=3.0),
        make_bet(settlement="WON", odds=4.0),
    ]

    item = engine.analyze(records).strategies[0]

    assert item.average_odds == pytest.approx(3.0)


def test_zero_profit_is_rejected_when_minimum_roi_is_positive(engine):
    records = [
        make_bet(settlement="WON", stake=10, odds=2),
        make_bet(settlement="LOST", stake=10, odds=2),
        make_bet(settlement="WON", stake=10, odds=2),
        make_bet(settlement="LOST", stake=10, odds=2),
    ]

    item = engine.analyze(records).strategies[0]

    assert item.profit_loss == pytest.approx(0)
    assert item.evaluation_status == "REJECTED"


def test_empty_input(engine):
    result = engine.analyze([])

    assert result.strategy_count == 0
    assert result.overall_status == "NO_STRATEGIES"


def test_summary_counts(engine):
    records = [
        make_bet(strategy="A", settlement="WON"),
        make_bet(strategy="A", settlement="WON"),
        make_bet(strategy="A", settlement="LOST"),
        make_bet(strategy="B", settlement="LOST"),
        make_bet(strategy="B", settlement="LOST"),
        make_bet(strategy="B", settlement="WON"),
        make_bet(strategy="C", settlement="WON"),
    ]

    result = engine.analyze(records)

    assert result.qualified_count == 1
    assert result.rejected_count == 1
    assert result.review_count == 1
    assert result.overall_status == "PARTIALLY_QUALIFIED"


@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_minimum_settled_bets(value):
    with pytest.raises(AutomatedStrategyEvaluationError):
        AutomatedStrategyEvaluationEngine(
            minimum_settled_bets=value
        )


@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_minimum_decisive_bets(value):
    with pytest.raises(AutomatedStrategyEvaluationError):
        AutomatedStrategyEvaluationEngine(
            minimum_decisive_bets=value
        )


@pytest.mark.parametrize("value", [-1.1, float("nan"), float("inf"), True])
def test_invalid_minimum_roi(value):
    with pytest.raises(AutomatedStrategyEvaluationError):
        AutomatedStrategyEvaluationEngine(minimum_roi=value)


def test_non_list_input_is_rejected(engine):
    with pytest.raises(AutomatedStrategyEvaluationError):
        engine.analyze("not a list")


@pytest.mark.parametrize("name", ["", " ", None, 123])
def test_invalid_strategy_name_is_rejected(engine, name):
    record = make_bet()
    record["strategy_name"] = name

    with pytest.raises(AutomatedStrategyEvaluationError):
        engine.analyze([record])


@pytest.mark.parametrize("status", ["UNKNOWN", "", None])
def test_invalid_status_is_rejected(engine, status):
    record = make_bet()
    record["status"] = status

    with pytest.raises(AutomatedStrategyEvaluationError):
        engine.analyze([record])


@pytest.mark.parametrize("settlement", ["UNKNOWN", "", None])
def test_invalid_settlement_is_rejected(engine, settlement):
    record = make_bet(settlement=settlement)

    with pytest.raises(AutomatedStrategyEvaluationError):
        engine.analyze([record])


@pytest.mark.parametrize("stake", [0, -1, float("nan"), float("inf"), True])
def test_invalid_stake_is_rejected(engine, stake):
    record = make_bet(stake=stake)

    with pytest.raises(AutomatedStrategyEvaluationError):
        engine.analyze([record])


@pytest.mark.parametrize("odds", [1, 0, -1, float("nan"), float("inf"), True])
def test_invalid_odds_are_rejected(engine, odds):
    record = make_bet(odds=odds)

    with pytest.raises(AutomatedStrategyEvaluationError):
        engine.analyze([record])


def test_dictionary_records_are_supported(engine):
    records = [
        make_bet(settlement="WON"),
        make_bet(settlement="WON"),
        make_bet(settlement="LOST"),
    ]

    result = engine.analyze(records)

    assert isinstance(result, AutomatedStrategyEvaluationResult)
    assert isinstance(result.strategies[0], StrategyEvaluation)


def test_overall_status_review_required(engine):
    records = [
        make_bet(strategy="A", settlement="WON"),
    ]

    result = engine.analyze(records)

    assert result.overall_status == "REVIEW_REQUIRED"


def test_overall_status_none_qualified(engine):
    records = [
        make_bet(strategy="A", settlement="LOST"),
        make_bet(strategy="A", settlement="LOST"),
        make_bet(strategy="A", settlement="WON"),
    ]

    result = engine.analyze(records)

    assert result.overall_status == "NONE_QUALIFIED"


def test_no_decisive_bets_has_no_roi(engine):
    records = [
        make_bet(settlement="VOID"),
        make_bet(settlement="VOID"),
        make_bet(settlement="VOID"),
    ]

    item = engine.analyze(records).strategies[0]

    assert item.roi is None
    assert item.win_rate is None
    assert item.loss_rate is None
    assert item.evaluation_status == "REVIEW"


def test_results_are_sorted_by_strategy_name(engine):
    records = [
        make_bet(strategy="Z"),
        make_bet(strategy="A"),
    ]

    result = engine.analyze(records)

    assert [
        item.strategy_name for item in result.strategies
    ] == ["A", "Z"]


def test_warnings_explain_historical_limitations(engine):
    result = engine.analyze([])

    assert any(
        "future" in warning.lower()
        for warning in result.warnings
    )
