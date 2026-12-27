
import pytest

from python.prediction.risk_adjusted_strategy_selection_engine import (
    RiskAdjustedStrategySelectionEngine,
    RiskAdjustedStrategySelectionError,
)


def make_evaluation(
    name="Strategy A",
    *,
    evaluation_status="QUALIFIED",
    roi=0.20,
    win_rate=0.60,
    loss_rate=0.40,
    average_odds=2.0,
    decisive_bets=40,
    sample_sufficient=True,
):
    return {
        "strategy_name": name,
        "evaluation_status": evaluation_status,
        "roi": roi,
        "win_rate": win_rate,
        "loss_rate": loss_rate,
        "average_odds": average_odds,
        "decisive_bets": decisive_bets,
        "sample_sufficient": sample_sufficient,
    }


def make_risk(
    *,
    drawdown=0.05,
    losing_streak=2,
    status="NORMAL",
):
    return {
        "maximum_drawdown_percentage": drawdown,
        "longest_losing_streak": losing_streak,
        "risk_status": status,
    }


def test_profitable_strategy_qualifies_with_complete_risk_data():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [make_evaluation()],
        risk_profiles={"Strategy A": make_risk()},
    )

    assert result.strategy_count == 1
    assert result.qualified_count == 1
    assert result.selected_strategy == "Strategy A"
    assert result.strategies[0].selection_status == "QUALIFIED"
    assert result.strategies[0].rank == 1
    assert result.strategies[0].risk_adjusted_score > 0


def test_missing_risk_profile_requires_review():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze([make_evaluation()])

    assert result.review_count == 1
    assert result.selected_strategy is None
    assert result.strategies[0].selection_status == "REVIEW"
    assert any("Drawdown data" in reason for reason in result.strategies[0].reasons)


def test_low_roi_is_rejected():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [make_evaluation(roi=0.01)],
        risk_profiles={"Strategy A": make_risk()},
    )

    assert result.rejected_count == 1
    assert result.strategies[0].selection_status == "REJECTED"


def test_high_loss_rate_is_rejected():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [make_evaluation(loss_rate=0.75)],
        risk_profiles={"Strategy A": make_risk()},
    )

    assert result.strategies[0].selection_status == "REJECTED"


def test_insufficient_sample_requires_review():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [
            make_evaluation(
                decisive_bets=10,
                sample_sufficient=False,
            )
        ],
        risk_profiles={"Strategy A": make_risk()},
    )

    assert result.review_count == 1
    assert result.strategies[0].selection_status == "REVIEW"


def test_small_decisive_sample_requires_review():
    engine = RiskAdjustedStrategySelectionEngine(
        minimum_decisive_bets=30
    )

    result = engine.analyze(
        [make_evaluation(decisive_bets=20)],
        risk_profiles={"Strategy A": make_risk()},
    )

    assert result.strategies[0].selection_status == "REVIEW"


def test_excessive_average_odds_requires_review():
    engine = RiskAdjustedStrategySelectionEngine(
        maximum_average_odds=3.0
    )

    result = engine.analyze(
        [make_evaluation(average_odds=3.5)],
        risk_profiles={"Strategy A": make_risk()},
    )

    assert result.strategies[0].selection_status == "REVIEW"


def test_drawdown_at_limit_is_rejected():
    engine = RiskAdjustedStrategySelectionEngine(
        maximum_drawdown_percentage=0.15
    )

    result = engine.analyze(
        [make_evaluation()],
        risk_profiles={
            "Strategy A": make_risk(drawdown=0.15)
        },
    )

    assert result.strategies[0].selection_status == "REJECTED"


def test_excessive_losing_streak_is_rejected():
    engine = RiskAdjustedStrategySelectionEngine(
        maximum_losing_streak=7
    )

    result = engine.analyze(
        [make_evaluation()],
        risk_profiles={
            "Strategy A": make_risk(losing_streak=7)
        },
    )

    assert result.strategies[0].selection_status == "REJECTED"


def test_stop_risk_status_is_rejected():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [make_evaluation()],
        risk_profiles={
            "Strategy A": make_risk(status="STOP")
        },
    )

    assert result.strategies[0].selection_status == "REJECTED"


def test_restricted_risk_status_requires_review():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [make_evaluation()],
        risk_profiles={
            "Strategy A": make_risk(status="RESTRICTED")
        },
    )

    assert result.strategies[0].selection_status == "REVIEW"


def test_warning_risk_status_requires_review():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [make_evaluation()],
        risk_profiles={
            "Strategy A": make_risk(status="WARNING")
        },
    )

    assert result.strategies[0].selection_status == "REVIEW"


def test_engine_049_rejected_strategy_remains_rejected():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [
            make_evaluation(
                evaluation_status="REJECTED",
                roi=0.20,
            )
        ],
        risk_profiles={"Strategy A": make_risk()},
    )

    assert result.strategies[0].selection_status == "REJECTED"


def test_engine_049_review_strategy_remains_under_review():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [
            make_evaluation(
                evaluation_status="REVIEW",
                roi=0.20,
            )
        ],
        risk_profiles={"Strategy A": make_risk()},
    )

    assert result.strategies[0].selection_status == "REVIEW"


def test_higher_risk_adjusted_score_ranks_first():
    engine = RiskAdjustedStrategySelectionEngine()

    evaluations = [
        make_evaluation(
            "Lower return",
            roi=0.10,
            loss_rate=0.50,
        ),
        make_evaluation(
            "Higher return",
            roi=0.30,
            loss_rate=0.35,
        ),
    ]
    profiles = {
        "Lower return": make_risk(drawdown=0.08, losing_streak=3),
        "Higher return": make_risk(drawdown=0.04, losing_streak=2),
    }

    result = engine.analyze(
        evaluations,
        risk_profiles=profiles,
    )

    assert result.strategies[0].strategy_name == "Higher return"
    assert result.strategies[0].rank == 1
    assert result.strategies[1].rank == 2


def test_missing_risk_profile_does_not_qualify_strategy():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [
            make_evaluation("Complete"),
            make_evaluation("Missing"),
        ],
        risk_profiles={
            "Complete": make_risk(),
        },
    )

    statuses = {
        item.strategy_name: item.selection_status
        for item in result.strategies
    }

    assert statuses["Complete"] == "QUALIFIED"
    assert statuses["Missing"] == "REVIEW"
    assert result.selected_strategy == "Complete"


def test_empty_input():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze([])

    assert result.strategy_count == 0
    assert result.qualified_count == 0
    assert result.review_count == 0
    assert result.rejected_count == 0
    assert result.selected_strategy is None
    assert result.overall_status == "NO_STRATEGIES"


def test_summary_counts():
    engine = RiskAdjustedStrategySelectionEngine()

    evaluations = [
        make_evaluation("Qualified"),
        make_evaluation("Review", sample_sufficient=False),
        make_evaluation("Rejected", roi=-0.10),
    ]
    profiles = {
        "Qualified": make_risk(),
        "Review": make_risk(),
        "Rejected": make_risk(),
    }

    result = engine.analyze(
        evaluations,
        risk_profiles=profiles,
    )

    assert result.strategy_count == 3
    assert result.qualified_count == 1
    assert result.review_count == 1
    assert result.rejected_count == 1
    assert result.overall_status == "SELECTION_AVAILABLE"


def test_all_rejected_summary():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [make_evaluation(roi=-0.10)],
        risk_profiles={"Strategy A": make_risk()},
    )

    assert result.overall_status == "NONE_QUALIFIED"
    assert result.selected_strategy is None


def test_invalid_evaluation_status():
    engine = RiskAdjustedStrategySelectionEngine()

    with pytest.raises(RiskAdjustedStrategySelectionError):
        engine.analyze(
            [make_evaluation(evaluation_status="UNKNOWN")]
        )


def test_invalid_roi():
    engine = RiskAdjustedStrategySelectionEngine()

    with pytest.raises(RiskAdjustedStrategySelectionError):
        engine.analyze(
            [make_evaluation(roi=float("nan"))]
        )


def test_invalid_rates():
    engine = RiskAdjustedStrategySelectionEngine()

    with pytest.raises(RiskAdjustedStrategySelectionError):
        engine.analyze(
            [make_evaluation(loss_rate=1.5)]
        )


def test_invalid_risk_status():
    engine = RiskAdjustedStrategySelectionEngine()

    with pytest.raises(RiskAdjustedStrategySelectionError):
        engine.analyze(
            [make_evaluation()],
            risk_profiles={
                "Strategy A": make_risk(status="UNKNOWN")
            },
        )


def test_invalid_drawdown():
    engine = RiskAdjustedStrategySelectionEngine()

    with pytest.raises(RiskAdjustedStrategySelectionError):
        engine.analyze(
            [make_evaluation()],
            risk_profiles={
                "Strategy A": make_risk(drawdown=1.5)
            },
        )


def test_invalid_losing_streak():
    engine = RiskAdjustedStrategySelectionEngine()

    with pytest.raises(RiskAdjustedStrategySelectionError):
        engine.analyze(
            [make_evaluation()],
            risk_profiles={
                "Strategy A": make_risk(losing_streak=-1)
            },
        )


def test_duplicate_strategy_names_are_rejected():
    engine = RiskAdjustedStrategySelectionEngine()

    with pytest.raises(RiskAdjustedStrategySelectionError):
        engine.analyze(
            [
                make_evaluation("Duplicate"),
                make_evaluation("Duplicate"),
            ]
        )


def test_dictionary_evaluations_are_supported():
    engine = RiskAdjustedStrategySelectionEngine()

    result = engine.analyze(
        [make_evaluation()],
        risk_profiles={"Strategy A": make_risk()},
    )

    assert result.strategies[0].strategy_name == "Strategy A"


def test_invalid_evaluations_container():
    engine = RiskAdjustedStrategySelectionEngine()

    with pytest.raises(RiskAdjustedStrategySelectionError):
        engine.analyze("not a list")


def test_invalid_risk_profiles_container():
    engine = RiskAdjustedStrategySelectionEngine()

    with pytest.raises(RiskAdjustedStrategySelectionError):
        engine.analyze(
            [make_evaluation()],
            risk_profiles=[],
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum_roi": float("nan")},
        {"minimum_decisive_bets": 0},
        {"maximum_loss_rate": 1.5},
        {"maximum_average_odds": 1.0},
        {"maximum_drawdown_percentage": 0.0},
        {"maximum_losing_streak": 0},
    ],
)
def test_invalid_engine_configuration(kwargs):
    with pytest.raises(RiskAdjustedStrategySelectionError):
        RiskAdjustedStrategySelectionEngine(**kwargs)
