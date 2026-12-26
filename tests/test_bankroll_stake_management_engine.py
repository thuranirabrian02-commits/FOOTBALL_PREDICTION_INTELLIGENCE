
from types import SimpleNamespace

import pytest

from python.prediction.bankroll_stake_management_engine import (
    BankrollStakeManagementEngine,
    BankrollStakeManagementError,
)


def make_opportunity(
    status="QUALIFIED",
    odds=2.0,
    probability=0.60,
    ev=0.20,
    outcome="home",
):
    return SimpleNamespace(
        status=status,
        market="1X2",
        outcome="home",
        decimal_odds=odds,
        model_probability=probability,
        expected_value=ev,
    )


def test_fixed_percentage_single_stake():
    engine = BankrollStakeManagementEngine()

    result = engine.analyze_single(
        make_opportunity(),
        bankroll=1000,
    )

    assert result.decisions[0].recommended_stake == 10.0
    assert result.total_recommended_stake == 10.0
    assert result.daily_exposure_after == 10.0


@pytest.mark.parametrize(
    "status",
    ["REVIEW", "REJECTED", None],
)
def test_non_qualified_opportunity_is_blocked(status):
    engine = BankrollStakeManagementEngine()

    result = engine.analyze_single(
        make_opportunity(status=status),
        bankroll=1000,
    )

    assert result.decisions[0].recommended_stake == 0
    assert result.decisions[0].status == "BLOCKED"


def test_fractional_kelly_stake_is_capped():
    engine = BankrollStakeManagementEngine()

    result = engine.analyze_single(
        make_opportunity(
            odds=2.0,
            probability=0.60,
        ),
        bankroll=1000,
        method="fractional_kelly",
    )

    # Full Kelly = 20%.
    # Quarter Kelly = 5%.
    # Maximum selection stake = 2%.
    assert result.decisions[0].recommended_stake == 20.0


def test_daily_exposure_cap_limits_stake():
    engine = BankrollStakeManagementEngine()

    result = engine.analyze_single(
        make_opportunity(),
        bankroll=1000,
        daily_exposure=45,
    )

    assert result.decisions[0].recommended_stake == 5.0
    assert result.daily_exposure_after == 50.0
    assert result.remaining_daily_exposure == 0.0


def test_daily_cap_already_reached():
    engine = BankrollStakeManagementEngine()

    result = engine.analyze_single(
        make_opportunity(),
        bankroll=1000,
        daily_exposure=50,
    )

    assert result.total_recommended_stake == 0


def test_non_positive_ev_is_blocked():
    engine = BankrollStakeManagementEngine()

    result = engine.analyze_single(
        make_opportunity(ev=0),
        bankroll=1000,
    )

    assert result.total_recommended_stake == 0
    assert result.decisions[0].status == "BLOCKED"


def test_batch_shares_daily_exposure_cap():
    engine = BankrollStakeManagementEngine()

    opportunities = [
        make_opportunity(outcome="home"),
        make_opportunity(outcome="away"),
        make_opportunity(outcome="draw"),
    ]

    result = engine.analyze_opportunities(
        opportunities,
        bankroll=1000,
    )

    assert result.total_recommended_stake == 30.0
    assert result.daily_exposure_after == 30.0
    assert result.remaining_daily_exposure == 20.0


def test_batch_does_not_exceed_daily_cap():
    engine = BankrollStakeManagementEngine()

    opportunities = [
        make_opportunity(),
        make_opportunity(outcome="away"),
        make_opportunity(outcome="draw"),
    ]

    result = engine.analyze_opportunities(
        opportunities,
        bankroll=1000,
        daily_exposure=40,
    )

    assert result.total_recommended_stake == 10.0
    assert result.daily_exposure_after == 50.0


def test_accumulator_uses_explicit_joint_probability():
    engine = BankrollStakeManagementEngine()

    legs = [
        SimpleNamespace(
            market="BTTS",
            outcome="yes",
        ),
        SimpleNamespace(
            market="total_goals",
            outcome="over_2.5",
        ),
    ]

    accumulator = SimpleNamespace(
        legs=legs,
        combined_odds=2.8,
        joint_probability=0.40,
        expected_value=0.12,
        value_status="positive",
    )

    screening = SimpleNamespace(
        opportunities={
            "BTTS": {
                "yes": SimpleNamespace(status="QUALIFIED"),
            },
            "total_goals": {
                "over_2.5": SimpleNamespace(
                    status="QUALIFIED"
                ),
            },
        }
    )

    result = engine.analyze_accumulator(
        accumulator,
        screening,
        bankroll=1000,
    )

    decision = result.decisions[0]

    assert decision.recommended_stake == 10.0
    assert decision.estimated_probability == 0.40

    assert any(
        "joint_probability" in reason
        for reason in decision.reasons
    )


def test_accumulator_blocked_if_one_leg_not_qualified():
    engine = BankrollStakeManagementEngine()

    legs = [
        SimpleNamespace(
            market="BTTS",
            outcome="yes",
        ),
        SimpleNamespace(
            market="total_goals",
            outcome="over_2.5",
        ),
    ]

    accumulator = SimpleNamespace(
        legs=legs,
        combined_odds=2.8,
        joint_probability=0.40,
        expected_value=0.12,
        value_status="positive",
    )

    screening = SimpleNamespace(
        opportunities={
            "BTTS": {
                "yes": SimpleNamespace(status="QUALIFIED"),
            },
            "total_goals": {
                "over_2.5": SimpleNamespace(status="REVIEW"),
            },
        }
    )

    result = engine.analyze_accumulator(
        accumulator,
        screening,
        bankroll=1000,
    )

    assert result.total_recommended_stake == 0
    assert result.decisions[0].status == "BLOCKED"


@pytest.mark.parametrize(
    "bankroll, exposure",
    [
        (0, 0),
        (100, -1),
        (100, 101),
    ],
)
def test_invalid_bankroll_or_exposure(
    bankroll,
    exposure,
):
    engine = BankrollStakeManagementEngine()

    with pytest.raises(BankrollStakeManagementError):
        engine.analyze_single(
            make_opportunity(),
            bankroll=bankroll,
            daily_exposure=exposure,
        )


def test_invalid_staking_method():
    engine = BankrollStakeManagementEngine()

    with pytest.raises(BankrollStakeManagementError):
        engine.analyze_single(
            make_opportunity(),
            bankroll=1000,
            method="martingale",
        )


def test_invalid_configuration():
    with pytest.raises(BankrollStakeManagementError):
        BankrollStakeManagementEngine(
            fixed_stake_fraction=0.03,
            maximum_stake_fraction=0.02,
        )
