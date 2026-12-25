from types import SimpleNamespace

import pytest

from python.prediction.betting_opportunity_screening_engine import (
    BettingOpportunityScreeningEngine,
    BettingOpportunityScreeningError,
)


def value(status="positive", edge=0.04, ev=0.10):
    return SimpleNamespace(
        decimal_odds=2.2,
        model_probability=0.50,
        probability_edge=edge,
        expected_value=ev,
        value_status=status,
    )


def assessment(item=None):
    return SimpleNamespace(assessments={"1X2": {"home_win": item or value()}})


def uncertainty(level="HIGH", score=0.85, matches=12):
    item = SimpleNamespace(
        confidence_level=level,
        confidence_score=score,
        minimum_historical_matches=matches,
    )
    return SimpleNamespace(
        markets={"1X2": SimpleNamespace(outcomes={"home_win": item})}
    )


def explanation(disagreement=0.04):
    item = SimpleNamespace(disagreement=disagreement)
    return SimpleNamespace(market_comparisons={"1X2.home_win": item})


def run(item=None, uncertainty_result=None, explanation_result=None):
    return BettingOpportunityScreeningEngine().analyze(
        assessment(item),
        uncertainty_result if uncertainty_result is not None else uncertainty(),
        explanation_result if explanation_result is not None else explanation(),
    )


def test_positive_value_with_strong_evidence_qualifies():
    result = run()
    assert result.opportunities["1X2"]["home_win"].status == "QUALIFIED"
    assert result.qualified_count == 1
    assert result.status == "OPPORTUNITIES_FOUND"


@pytest.mark.parametrize("level", ["LOW", "INSUFFICIENT"])
def test_low_confidence_requires_review(level):
    result = run(uncertainty_result=uncertainty(level=level))
    assert result.review_count == 1


def test_missing_uncertainty_requires_review():
    result = BettingOpportunityScreeningEngine().analyze(
        assessment(), None, explanation()
    )
    assert result.review_count == 1
    assert result.warnings


def test_low_confidence_score_requires_review():
    assert run(uncertainty_result=uncertainty(score=0.3)).review_count == 1


def test_small_sample_requires_review():
    assert run(uncertainty_result=uncertainty(matches=2)).review_count == 1


def test_large_model_disagreement_requires_review():
    assert run(explanation_result=explanation(0.3)).review_count == 1


@pytest.mark.parametrize(
    "item",
    [
        value("negative", -0.1, -0.2),
        value("neutral", 0.01, 0.01),
        value("positive", -0.01, 0.1),
        value("positive", 0.1, -0.01),
    ],
)
def test_non_positive_value_is_rejected(item):
    assert run(item=item).rejected_count == 1


def test_missing_uncertainty_outcome_requires_review():
    empty = SimpleNamespace(
        markets={"1X2": SimpleNamespace(outcomes={})}
    )
    assert run(uncertainty_result=empty).review_count == 1


def test_missing_explanation_does_not_block_strong_uncertainty():
    result = BettingOpportunityScreeningEngine().analyze(
        assessment(), uncertainty(), None
    )
    assert result.qualified_count == 1


def test_explanation_without_matching_comparison_is_reported():
    result = run(
        explanation_result=SimpleNamespace(market_comparisons={})
    )
    item = result.opportunities["1X2"]["home_win"]
    assert item.status == "QUALIFIED"
    assert any("No cross-model comparison" in reason for reason in item.reasons)


def test_multiple_outcomes_are_counted():
    values = SimpleNamespace(assessments={
        "BTTS": {
            "yes": value(),
            "no": value("negative", -0.1, -0.2),
        }
    })
    uncertainty_result = SimpleNamespace(markets={
        "BTTS": SimpleNamespace(outcomes={
            name: SimpleNamespace(
                confidence_level="HIGH",
                confidence_score=0.9,
                minimum_historical_matches=10,
            )
            for name in ("yes", "no")
        })
    })
    explanation_result = SimpleNamespace(market_comparisons={
        f"BTTS.{name}": SimpleNamespace(disagreement=0.02)
        for name in ("yes", "no")
    })
    result = BettingOpportunityScreeningEngine().analyze(
        values, uncertainty_result, explanation_result
    )
    assert (result.qualified_count, result.rejected_count) == (1, 1)


def test_summary_contains_screening_decision():
    result = run()
    summary = result.summary()
    assert summary["opportunities"]["1X2"]["home_win"]["status"] == "QUALIFIED"


@pytest.mark.parametrize("minimum", [0, -1, True, 1.5])
def test_invalid_minimum_matches(minimum):
    with pytest.raises(BettingOpportunityScreeningError):
        BettingOpportunityScreeningEngine(minimum_historical_matches=minimum)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True])
def test_invalid_thresholds(threshold):
    with pytest.raises(BettingOpportunityScreeningError):
        BettingOpportunityScreeningEngine(
            maximum_model_disagreement=threshold
        )


def test_invalid_confidence_level_is_rejected():
    with pytest.raises(BettingOpportunityScreeningError):
        run(uncertainty_result=uncertainty(level="UNKNOWN"))


def test_invalid_disagreement_is_rejected():
    with pytest.raises(BettingOpportunityScreeningError):
        run(explanation_result=explanation(1.5))


def test_invalid_value_metric_is_rejected():
    item = value()
    item.expected_value = float("nan")
    with pytest.raises(BettingOpportunityScreeningError):
        run(item=item)


def test_empty_assessments_are_rejected():
    with pytest.raises(BettingOpportunityScreeningError):
        BettingOpportunityScreeningEngine().analyze(
            SimpleNamespace(assessments={}), uncertainty()
        )


def test_input_assessment_is_not_mutated():
    item = value()
    before = vars(item).copy()
    run(item=item)
    assert vars(item) == before


def test_all_rejected_result_status():
    result = run(item=value("negative", -0.1, -0.2))
    assert result.status == "NO_QUALIFIED_OPPORTUNITIES"
