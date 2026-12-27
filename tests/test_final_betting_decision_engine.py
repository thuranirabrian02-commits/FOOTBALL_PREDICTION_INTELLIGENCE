
from dataclasses import dataclass

import pytest

from python.prediction.final_betting_decision_engine import (
    FinalBettingDecisionEngine,
    FinalBettingDecisionError,
)


@dataclass
class FakeMarket:
    market: str = "1X2"
    outcome: str = "home_win"
    decimal_odds: float = 2.0
    expected_value: float = 0.20
    selection_status: str = "SELECTED"
    screening_status: str = "QUALIFIED"


@dataclass
class FakeBestResult:
    selected: object


@dataclass
class FakeRiskSelection:
    fixture_id: str = "f1"
    market: str = "1X2"
    outcome: str = "home_win"
    approved_stake: float = 10.0
    status: str = "APPROVED"


@dataclass
class FakeRiskResult:
    selections: list


@dataclass
class FakeLeg:
    fixture_id: str
    market: str = "1X2"
    outcome: str = "home_win"


@dataclass
class FakeAccumulator:
    legs: list
    combined_odds: float = 2.70
    joint_probability: float = 0.45
    expected_value: float = 0.215
    status: str = "VALIDATED"


@dataclass
class FakeAccumulatorResult:
    accumulators: list
    status: str = "VALIDATED"


def single_inputs():
    return {
        "best_market_result": FakeBestResult(FakeMarket()),
        "single_fixture_id": "f1",
        "risk_control_result": FakeRiskResult(
            [FakeRiskSelection()]
        ),
    }


@pytest.fixture
def engine():
    return FinalBettingDecisionEngine()


def test_engine_initializes():
    engine = FinalBettingDecisionEngine()

    assert engine.minimum_expected_value == 0
    assert engine.maximum_decisions == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum_expected_value": -0.1},
        {"minimum_expected_value": float("nan")},
        {"minimum_expected_value": float("inf")},
        {"maximum_decisions": 0},
        {"maximum_decisions": True},
        {"maximum_decisions": 1.5},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(FinalBettingDecisionError):
        FinalBettingDecisionEngine(**kwargs)


def test_approved_single_selection_is_accepted(engine):
    result = engine.analyze(**single_inputs())

    assert result.status == "APPROVED"
    assert result.approved_count == 1
    assert result.decisions[0].decision_type == "SINGLE"
    assert result.decisions[0].approved_stake == 10.0


def test_missing_risk_control_result_is_rejected(engine):
    inputs = single_inputs()
    inputs["risk_control_result"] = None

    with pytest.raises(FinalBettingDecisionError):
        engine.analyze(**inputs)


@pytest.mark.parametrize(
    "risk_status",
    ["REJECTED", "RESTRICTED", "PENDING"],
)
def test_non_approved_single_is_not_selected(engine, risk_status):
    inputs = single_inputs()
    inputs["risk_control_result"] = FakeRiskResult(
        [FakeRiskSelection(status=risk_status)]
    )

    result = engine.analyze(**inputs)

    assert result.status == "NO_BET"
    assert result.approved_count == 0


def test_missing_single_fixture_id_is_rejected(engine):
    inputs = single_inputs()
    inputs["single_fixture_id"] = ""

    with pytest.raises(FinalBettingDecisionError):
        engine.analyze(**inputs)


def test_best_market_without_selection_returns_no_bet(engine):
    result = engine.analyze(
        best_market_result=FakeBestResult(None),
        single_fixture_id="f1",
        risk_control_result=FakeRiskResult([]),
    )

    assert result.status == "NO_BET"


@pytest.mark.parametrize(
    "strategy_status",
    ["REVIEW", "REJECTED", "INSUFFICIENT", "UNKNOWN"],
)
def test_strategy_gate_blocks_betting(engine, strategy_status):
    result = engine.analyze(
        **single_inputs(),
        strategy_status=strategy_status,
    )

    assert result.status == "NO_BET"
    assert result.decisions == []


@pytest.mark.parametrize(
    "drawdown_status",
    ["WARNING", "RESTRICTED", "STOP", "UNKNOWN"],
)
def test_drawdown_gate_blocks_betting(engine, drawdown_status):
    result = engine.analyze(
        **single_inputs(),
        drawdown_status=drawdown_status,
    )

    assert result.status == "NO_BET"
    assert result.decisions == []


def test_valid_accumulator_requires_separate_risk_approval(engine):
    accumulator = FakeAccumulator(
        legs=[FakeLeg("f1"), FakeLeg("f2")]
    )

    result = engine.analyze(
        accumulator_result=FakeAccumulatorResult([accumulator]),
    )

    assert result.status == "NO_BET"


def test_valid_and_risk_approved_accumulator_is_accepted(engine):
    accumulator = FakeAccumulator(
        legs=[FakeLeg("f1"), FakeLeg("f2")]
    )

    result = engine.analyze(
        accumulator_result=FakeAccumulatorResult([accumulator]),
        accumulator_risk_approvals=[
            {
                "accumulator_index": 0,
                "status": "APPROVED",
                "approved_stake": 5.0,
            }
        ],
    )

    assert result.status == "APPROVED"
    assert result.approved_count == 1
    assert result.decisions[0].decision_type == "ACCUMULATOR"
    assert result.decisions[0].approved_stake == 5.0


def test_review_accumulator_is_rejected(engine):
    accumulator = FakeAccumulator(
        legs=[FakeLeg("f1"), FakeLeg("f2")],
        status="REVIEW",
    )

    result = engine.analyze(
        accumulator_result=FakeAccumulatorResult([accumulator]),
        accumulator_risk_approvals=[
            {
                "accumulator_index": 0,
                "status": "APPROVED",
                "approved_stake": 5.0,
            }
        ],
    )

    assert result.status == "NO_BET"


def test_accumulator_without_joint_probability_is_rejected(engine):
    accumulator = FakeAccumulator(
        legs=[FakeLeg("f1"), FakeLeg("f2")],
        joint_probability=None,
    )

    result = engine.analyze(
        accumulator_result=FakeAccumulatorResult([accumulator]),
        accumulator_risk_approvals=[
            {
                "accumulator_index": 0,
                "status": "APPROVED",
                "approved_stake": 5.0,
            }
        ],
    )

    assert result.status == "NO_BET"


def test_duplicate_fixture_inside_accumulator_is_rejected(engine):
    accumulator = FakeAccumulator(
        legs=[FakeLeg("f1"), FakeLeg("f1")]
    )

    result = engine.analyze(
        accumulator_result=FakeAccumulatorResult([accumulator]),
        accumulator_risk_approvals=[
            {
                "accumulator_index": 0,
                "status": "APPROVED",
                "approved_stake": 5.0,
            }
        ],
    )

    assert result.status == "NO_BET"


def test_single_and_accumulator_overlapping_fixtures_are_not_both_selected(
    engine,
):
    accumulator = FakeAccumulator(
        legs=[FakeLeg("f1"), FakeLeg("f2")]
    )

    result = engine.analyze(
        **single_inputs(),
        accumulator_result=FakeAccumulatorResult([accumulator]),
        accumulator_risk_approvals=[
            {
                "accumulator_index": 0,
                "status": "APPROVED",
                "approved_stake": 5.0,
            }
        ],
    )

    assert result.approved_count == 1


def test_accumulator_approval_must_be_explicit(engine):
    accumulator = FakeAccumulator(
        legs=[FakeLeg("f1"), FakeLeg("f2")]
    )

    result = engine.analyze(
        accumulator_result=FakeAccumulatorResult([accumulator]),
        accumulator_risk_approvals=[
            {
                "accumulator_index": 0,
                "status": "RESTRICTED",
                "approved_stake": 5.0,
            }
        ],
    )

    assert result.status == "NO_BET"


def test_zero_accumulator_stake_is_rejected(engine):
    accumulator = FakeAccumulator(
        legs=[FakeLeg("f1"), FakeLeg("f2")]
    )

    result = engine.analyze(
        accumulator_result=FakeAccumulatorResult([accumulator]),
        accumulator_risk_approvals=[
            {
                "accumulator_index": 0,
                "status": "APPROVED",
                "approved_stake": 0,
            }
        ],
    )

    assert result.status == "NO_BET"


def test_maximum_decisions_is_respected():
    engine = FinalBettingDecisionEngine(maximum_decisions=1)

    accumulator_one = FakeAccumulator(
        legs=[FakeLeg("f1"), FakeLeg("f2")],
        expected_value=0.30,
    )
    accumulator_two = FakeAccumulator(
        legs=[FakeLeg("f3"), FakeLeg("f4")],
        expected_value=0.20,
    )

    result = engine.analyze(
        accumulator_result=FakeAccumulatorResult(
            [accumulator_one, accumulator_two]
        ),
        accumulator_risk_approvals=[
            {
                "accumulator_index": 0,
                "status": "APPROVED",
                "approved_stake": 5,
            },
            {
                "accumulator_index": 1,
                "status": "APPROVED",
                "approved_stake": 5,
            },
        ],
    )

    assert result.approved_count == 1
    assert result.rejected_count == 1


def test_non_list_accumulator_approvals_are_rejected(engine):
    with pytest.raises(FinalBettingDecisionError):
        engine.analyze(
            accumulator_result=FakeAccumulatorResult([]),
            accumulator_risk_approvals={},
        )


def test_non_text_strategy_status_is_rejected(engine):
    with pytest.raises(FinalBettingDecisionError):
        engine.analyze(strategy_status=None)


def test_non_text_drawdown_status_is_rejected(engine):
    with pytest.raises(FinalBettingDecisionError):
        engine.analyze(drawdown_status=None)
