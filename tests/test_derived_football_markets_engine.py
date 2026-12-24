
import pytest

from python.prediction.derived_football_markets_engine import (
    DerivedFootballMarketsEngine,
    DerivedFootballMarketsError,
)


@pytest.fixture
def engine():
    return DerivedFootballMarketsEngine()


@pytest.fixture
def scorelines():
    # A complete, deliberately simple joint scoreline distribution.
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



def test_double_chance_probabilities_are_derived_from_scorelines(
    engine, scorelines
):
    result = engine.analyze(scorelines)

    assert result.double_chance["1X"] == pytest.approx(0.70)
    assert result.double_chance["X2"] == pytest.approx(0.60)
    assert result.double_chance["12"] == pytest.approx(0.70)


def test_goal_margin_probabilities_are_complete(engine, scorelines):
    result = engine.analyze(scorelines)

    assert result.winning_goal_margin["home_by_1"] == pytest.approx(0.25)
    assert result.winning_goal_margin["home_by_2"] == pytest.approx(0.15)
    assert result.winning_goal_margin["draw"] == pytest.approx(0.30)
    assert result.winning_goal_margin["away_by_1"] == pytest.approx(0.20)
    assert result.winning_goal_margin["away_by_2"] == pytest.approx(0.10)
    assert sum(result.winning_goal_margin.values()) == pytest.approx(1.0)


def test_team_goal_totals_are_derived_from_joint_scorelines(
    engine, scorelines
):
    result = engine.analyze(
        scorelines,
        team_goal_lines=(0.5, 1.5),
    )

    assert result.team_totals["home"]["over_0_5"] == pytest.approx(0.70)
    assert result.team_totals["home"]["under_0_5"] == pytest.approx(0.30)
    assert result.team_totals["away"]["over_0_5"] == pytest.approx(0.60)
    assert result.team_totals["away"]["under_0_5"] == pytest.approx(0.40)

    assert result.team_totals["home"]["over_1_5"] == pytest.approx(0.25)
    assert result.team_totals["away"]["over_1_5"] == pytest.approx(0.20)


def test_total_goal_lines_include_over_and_under(engine, scorelines):
    result = engine.analyze(
        scorelines,
        total_goal_lines=(1.5, 2.5),
    )

    assert result.total_goals["over_1_5"] == pytest.approx(0.65)
    assert result.total_goals["under_1_5"] == pytest.approx(0.35)
    assert result.total_goals["over_2_5"] == pytest.approx(0.20)
    assert result.total_goals["under_2_5"] == pytest.approx(0.80)


def test_asian_handicap_quarter_line_reports_half_settlements(
    engine, scorelines
):
    result = engine.analyze(
        scorelines,
        asian_handicap_lines=(-0.25,),
    )

    values = result.asian_handicap["home_-0.25"]
    assert values["win"] == pytest.approx(0.40)
    assert values["half_loss"] == pytest.approx(0.30)
    assert values["loss"] == pytest.approx(0.30)
    assert values["push"] == pytest.approx(0.00)



def test_asian_handicap_positive_quarter_line(engine, scorelines):
    result = engine.analyze(
        scorelines,
        asian_handicap_lines=(0.25,),
    )

    values = result.asian_handicap["home_+0.25"]
    assert values["win"] == pytest.approx(0.40)
    assert values["half_win"] == pytest.approx(0.30)
    assert values["loss"] == pytest.approx(0.30)


def test_away_asian_handicap_is_consistent_with_home_handicap(
    engine, scorelines
):
    result = engine.analyze(
        scorelines,
        asian_handicap_lines=(-0.5, 0.5),
    )

    home_minus_half = result.asian_handicap["home_-0.5"]
    away_plus_half = result.asian_handicap["away_+0.5"]

    assert home_minus_half["win"] == pytest.approx(
        away_plus_half["loss"]
    )
    assert home_minus_half["loss"] == pytest.approx(
        away_plus_half["win"]
    )


def test_scoreline_probabilities_must_sum_to_one(engine):
    with pytest.raises(DerivedFootballMarketsError):
        engine.analyze({"1-0": 0.40, "0-1": 0.40})


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"1-x": 1.0},
        {"-1-0": 1.0},
        {"1.5-0": 1.0},
        {"1-0": -0.1, "0-1": 1.1},
        {"1-0": float("nan")},
    ],
)
def test_invalid_scoreline_distributions_are_rejected(engine, invalid):
    with pytest.raises(DerivedFootballMarketsError):
        engine.analyze(invalid)


def test_scoreline_probabilities_must_be_dictionary(engine):
    with pytest.raises(DerivedFootballMarketsError):
        engine.analyze([("1-0", 1.0)])


@pytest.mark.parametrize(
    "line",
    [float("nan"), float("inf"), "invalid"],
)
def test_invalid_market_lines_are_rejected(engine, scorelines, line):
    with pytest.raises(DerivedFootballMarketsError):
        engine.analyze(scorelines, total_goal_lines=(line,))


def test_result_summary_is_serializable(engine, scorelines):
    result = engine.analyze(scorelines)
    summary = result.summary()

    assert summary["probability_mass_covered"] == pytest.approx(1.0)
    assert "double_chance" in summary
    assert "asian_handicap" in summary
    assert "european_handicap" in summary
