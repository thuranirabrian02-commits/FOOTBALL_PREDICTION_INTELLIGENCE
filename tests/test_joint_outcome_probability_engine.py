
import pytest

from python.prediction.joint_outcome_probability_engine import (
    JointOutcomeProbabilityEngine,
    JointOutcomeProbabilityError,
)


@pytest.fixture
def engine():
    return JointOutcomeProbabilityEngine()


@pytest.fixture
def scorelines():
    return {
        "0-0": 0.10,
        "1-0": 0.15,
        "0-1": 0.10,
        "1-1": 0.20,
        "2-0": 0.15,
        "0-2": 0.10,
        "2-1": 0.10,
        "1-2": 0.10,
    }


def test_calculates_individual_selection_probabilities(
    engine, scorelines
):
    selections = [
        {"market": "1X2", "outcome": "home"},
        {"market": "BTTS", "outcome": "yes"},
    ]

    result = engine.analyze(scorelines, selections)

    assert result.leg_probabilities == pytest.approx([0.40, 0.40])


def test_calculates_joint_probability_from_scorelines(
    engine, scorelines
):
    selections = [
        {"market": "total_goals", "outcome": "over", "line": 1.5},
        {"market": "BTTS", "outcome": "yes"},
    ]

    result = engine.analyze(scorelines, selections)

    # Qualifying scorelines: 1-1, 2-1, 1-2.
    assert result.joint_probability == pytest.approx(0.40)


def test_does_not_assume_independence(engine, scorelines):
    selections = [
        {"market": "total_goals", "outcome": "over", "line": 1.5},
        {"market": "BTTS", "outcome": "yes"},
    ]

    result = engine.analyze(scorelines, selections)

    assert result.independent_probability_estimate == pytest.approx(
        0.65 * 0.40
    )
    assert result.joint_probability == pytest.approx(0.40)
    assert result.joint_probability != pytest.approx(
        result.independent_probability_estimate
    )


def test_detects_positive_correlation(engine, scorelines):
    selections = [
        {"market": "total_goals", "outcome": "over", "line": 1.5},
        {"market": "BTTS", "outcome": "yes"},
    ]

    result = engine.analyze(scorelines, selections)

    assert result.correlation_status == "positive"


def test_detects_negative_correlation(engine, scorelines):
    selections = [
        {"market": "1X2", "outcome": "home"},
        {"market": "BTTS", "outcome": "yes"},
    ]

    result = engine.analyze(scorelines, selections)

    assert result.joint_probability == pytest.approx(0.10)
    assert result.correlation_status == "negative"


def test_detects_approximately_independent_selections(
    engine, scorelines
):
    selections = [
        {"market": "1X2", "outcome": "home"},
        {"market": "1X2", "outcome": "away"},
    ]

    result = engine.analyze(scorelines, selections)

    assert result.joint_probability == pytest.approx(0.0)
    assert result.independent_probability_estimate == pytest.approx(
        0.40 * 0.30
    )
    assert result.correlation_status == "negative"


def test_calculates_correlation_adjustment(engine, scorelines):
    selections = [
        {"market": "total_goals", "outcome": "over", "line": 1.5},
        {"market": "BTTS", "outcome": "yes"},
    ]

    result = engine.analyze(scorelines, selections)

    assert result.correlation_adjustment == pytest.approx(
        0.40 / (0.65 * 0.40)
    )


def test_supports_double_chance(engine, scorelines):
    result = engine.analyze(
        scorelines,
        [
            {"market": "double_chance", "outcome": "1X"},
            {"market": "BTTS", "outcome": "no"},
        ],
    )

    assert result.leg_probabilities[0] == pytest.approx(0.70)
    assert result.leg_probabilities[1] == pytest.approx(0.60)

def test_supports_exact_score(engine, scorelines):
    result = engine.analyze(
        scorelines,
        [
            {"market": "exact_score", "outcome": "1-1"},
            {"market": "BTTS", "outcome": "yes"},
        ],
    )

    assert result.leg_probabilities[0] == pytest.approx(0.20)
    assert result.joint_probability == pytest.approx(0.20)


def test_supports_home_team_total(engine, scorelines):
    result = engine.analyze(
        scorelines,
        [
            {
                "market": "team_total",
                "team": "home",
                "outcome": "over",
                "line": 1.5,
            },
            {"market": "BTTS", "outcome": "yes"},
        ],
    )

    assert result.leg_probabilities[0] == pytest.approx(0.25)
    assert result.joint_probability == pytest.approx(0.10)


def test_supports_away_team_total(engine, scorelines):
    result = engine.analyze(
        scorelines,
        [
            {
                "market": "team_total",
                "team": "away",
                "outcome": "over",
                "line": 1.5,
            },
            {"market": "BTTS", "outcome": "yes"},
        ],
    )

    assert result.leg_probabilities[0] == pytest.approx(0.20)
    assert result.joint_probability == pytest.approx(0.10)


def test_supports_under_total_goals(engine, scorelines):
    result = engine.analyze(
        scorelines,
        [
            {"market": "total_goals", "outcome": "under", "line": 1.5},
            {"market": "BTTS", "outcome": "no"},
        ],
    )

    assert result.leg_probabilities[0] == pytest.approx(0.35)
    assert result.joint_probability == pytest.approx(0.35)


def test_reports_scoreline_coverage(engine, scorelines):
    result = engine.analyze(
        scorelines,
        [
            {"market": "1X2", "outcome": "home"},
            {"market": "BTTS", "outcome": "yes"},
        ],
    )

    assert result.scoreline_count == 8
    assert result.probability_mass_covered == pytest.approx(1.0)


def test_reports_qualifying_scoreline_count(engine, scorelines):
    result = engine.analyze(
        scorelines,
        [
            {"market": "total_goals", "outcome": "over", "line": 1.5},
            {"market": "BTTS", "outcome": "yes"},
        ],
    )

    assert result.qualifying_scoreline_count == 3


def test_rejects_empty_scoreline_distribution(engine):
    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            {},
            [
                {"market": "1X2", "outcome": "home"},
                {"market": "BTTS", "outcome": "yes"},
            ],
        )


def test_rejects_scoreline_probabilities_not_summing_to_one(engine):
    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            {"0-0": 0.40, "1-0": 0.40},
            [
                {"market": "1X2", "outcome": "home"},
                {"market": "BTTS", "outcome": "yes"},
            ],
        )


@pytest.mark.parametrize(
    "invalid_scoreline",
    ["1:0", "abc", "-1-0", "1.5-0", "01-0"],
)
def test_rejects_invalid_scoreline_keys(engine, invalid_scoreline):
    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            {invalid_scoreline: 1.0},
            [
                {"market": "1X2", "outcome": "home"},
                {"market": "BTTS", "outcome": "yes"},
            ],
        )


@pytest.mark.parametrize(
    "invalid_probability",
    [-0.1, 1.1, float("inf"), float("nan")],
)
def test_rejects_invalid_scoreline_probability(
    engine, invalid_probability
):
    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            {"0-0": invalid_probability},
            [
                {"market": "1X2", "outcome": "home"},
                {"market": "BTTS", "outcome": "yes"},
            ],
        )


def test_requires_at_least_two_selections(engine, scorelines):
    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            scorelines,
            [{"market": "1X2", "outcome": "home"}],
        )


def test_rejects_unsupported_market(engine, scorelines):
    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            scorelines,
            [
                {"market": "unknown_market", "outcome": "yes"},
                {"market": "BTTS", "outcome": "yes"},
            ],
        )


def test_rejects_invalid_1x2_outcome(engine, scorelines):
    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            scorelines,
            [
                {"market": "1X2", "outcome": "yes"},
                {"market": "BTTS", "outcome": "yes"},
            ],
        )


def test_rejects_invalid_double_chance_outcome(engine, scorelines):
    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            scorelines,
            [
                {"market": "double_chance", "outcome": "home"},
                {"market": "BTTS", "outcome": "yes"},
            ],
        )


def test_rejects_invalid_total_goals_line(engine, scorelines):
    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            scorelines,
            [
                {
                    "market": "total_goals",
                    "outcome": "over",
                    "line": -0.5,
                },
                {"market": "BTTS", "outcome": "yes"},
            ],
        )


def test_rejects_invalid_team_total_team(engine, scorelines):
    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            scorelines,
            [
                {
                    "market": "team_total",
                    "team": "both",
                    "outcome": "over",
                    "line": 1.5,
                },
                {"market": "BTTS", "outcome": "yes"},
            ],
        )


def test_rejects_duplicate_selections(engine, scorelines):
    selection = {"market": "BTTS", "outcome": "yes"}

    with pytest.raises(JointOutcomeProbabilityError):
        engine.analyze(
            scorelines,
            [
                selection,
                dict(selection),
            ],
        )


def test_does_not_modify_inputs(engine, scorelines):
    original_scorelines = dict(scorelines)
    selections = [
        {"market": "1X2", "outcome": "home"},
        {"market": "BTTS", "outcome": "yes"},
    ]
    original_selections = [dict(item) for item in selections]

    engine.analyze(scorelines, selections)

    assert scorelines == original_scorelines
    assert selections == original_selections


def test_summary_is_serializable(engine, scorelines):
    result = engine.analyze(
        scorelines,
        [
            {"market": "1X2", "outcome": "home"},
            {"market": "BTTS", "outcome": "yes"},
        ],
    )

    summary = result.summary()

    assert isinstance(summary, dict)
    assert summary["joint_probability"] == pytest.approx(0.10)
    assert summary["scoreline_count"] == 8


def test_constructor_rejects_invalid_tolerance():
    with pytest.raises(JointOutcomeProbabilityError):
        JointOutcomeProbabilityEngine(
            probability_tolerance=0
        )
